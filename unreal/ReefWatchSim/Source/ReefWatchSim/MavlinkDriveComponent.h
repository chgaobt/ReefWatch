// ReefWatchSim.
//
// UMavlinkDriveComponent - the vehicle end of the movement link (board/docs/CONTROL.md in the
// ReefWatch repo): MAVLink 2 over UDP to the KV260's control process (reefwatch_control, port
// 14550), beside the CSG2 vision link. The sim plays the vehicle:
//
//   sim -> board   LOCAL_POSITION_NED + ATTITUDE (every tick, up to SendRateHz), HEARTBEAT (1 Hz),
//                  COMMAND_LONG arm / disarm / mission start
//   board -> sim   SERVO_OUTPUT_RAW (ch1 motor, ch2 pan, ch3 tilt; the SAME pulse widths the FPGA
//                  puts on the pins), POSITION_TARGET_LOCAL_NED (the guidance aim point + heading),
//                  HEARTBEAT (custom_mode = FSM state), NAMED_VALUE_INT, STATUSTEXT, COMMAND_ACK
//
// Two ways to move the AUV (EMavDriveMode):
//   Physics - the pulses ARE the input: ESC + motor -> thrust, pan/tilt servos aim it, and a
//             rigid-body model (mass, drag, lever arm, pitch restoring moment) moves the AUV. This
//             is the real test of the board's controller (a neutral stub today, so it holds still).
//   Cheat   - fly straight at the board's aim point at the board's speed (kinematic), so the
//             mission FSM and guidance can be run end to end before a controller exists. The
//             pulses still animate the thruster.
//
// Frames: NED metres <-> Unreal cm: north = +X, east = +Y, down = -Z; yaw has the same sense.
// The component does not tick by itself: AAUVPawn calls Pump() then the motion step every frame,
// so the order (receive -> move -> send) is fixed.
//
// All the physical constants below are SIM CHOICES ("cheats"), not measurements; the bench
// calibration of the real ESC / motor / servos replaces them (see the comments on each).

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "HAL/CriticalSection.h"
#include "HAL/ThreadSafeBool.h"
#include "MavlinkDriveComponent.generated.h"

class FSocket;
class FInternetAddr;
class FRunnableThread;
class FMavStateSender;

UENUM(BlueprintType)
enum class EMavDriveMode : uint8
{
	/** Fly at the board's aim point (POSITION_TARGET_LOCAL_NED); pulses only animate. */
	Cheat,
	/** Pulses -> thrust and servo angles -> rigid-body motion. */
	Physics,
};

/** Board FSM states (reefwatch_control/fsm.py S), carried in HEARTBEAT.custom_mode. */
namespace RWBoardFsm
{
	enum : int32 { Unknown = -1, Disarmed = 0, Idle = 1, Descend = 2, PickPatch = 3, Transit = 4, Survey = 5, Evaluate = 6, Done = 7, Failsafe = 8 };
	const TCHAR* Name(int32 State);
	inline bool IsMoving(int32 S) { return S >= Descend && S <= Evaluate; }
}

UCLASS(ClassGroup = (ReefWatch), meta = (BlueprintSpawnableComponent))
class REEFWATCHSIM_API UMavlinkDriveComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UMavlinkDriveComponent();

	//~ Link ----------------------------------------------------------------------------------

	/** The board's control process. -mavlink=HOST[:PORT] overrides. IPv6 link-local works too: -mavlink=[fe80::1%21]:14550 */
	UPROPERTY(EditAnywhere, Category = "MAVLink")
	FString BoardHost = TEXT("127.0.0.1");

	UPROPERTY(EditAnywhere, Category = "MAVLink")
	int32 BoardPort = 14550;

	/**
	 * Vehicle state rate, Hz. Sent from its own thread (FMavStateSender) with the newest pose the
	 * game thread published, so a rendering hitch does not starve the board's 0.2 s watchdog (the
	 * first runs tripped it ~3 times a minute at 0.20-0.21 s). The sim's time stands still during a
	 * hitch, so repeating the last pose is the truth.
	 */
	UPROPERTY(EditAnywhere, Category = "MAVLink", meta = (ClampMin = "5.0", ClampMax = "200.0"))
	float SendRateHz = 50.0f;

	/** The sender goes quiet when the game thread has not published a pose for this long (a real hang): the board fails safe. */
	UPROPERTY(EditAnywhere, Category = "MAVLink")
	float StalePoseS = 2.0f;

	/** Our MAVLink system id (the board is 1). */
	UPROPERTY(EditAnywhere, Category = "MAVLink")
	int32 SystemId = 2;

	UPROPERTY(EditAnywhere, Category = "MAVLink")
	EMavDriveMode DriveMode = EMavDriveMode::Cheat;

	/** No SERVO_OUTPUT_RAW for this long = no pulse on any channel (the ESC stops, servos hold). */
	UPROPERTY(EditAnywhere, Category = "MAVLink")
	float PulseTimeoutS = 0.5f;

	/** Cheat mode: an aim point older than this is ignored (hold station). */
	UPROPERTY(EditAnywhere, Category = "MAVLink")
	float TargetTimeoutS = 0.3f;

	//~ ESC + motor (A2212 1000 KV on a 30 A ESC; replace with the bench calibration) ---------

	/** Below this pulse the ESC does not spin the motor (its deadband above 1000 us). 0 = no pulse.
	 *  Bench 2026-12-06 (ReadyToSky 30A, no throttle calibration): stops between 1005 and 1010 us,
	 *  starts from rest at 1010 us. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Motor")
	float MotorDeadbandUs = 1008.0f;

	/** Full throttle pulse. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Motor")
	float MotorFullUs = 2000.0f;

	/** Thrust at full throttle, N. Invented (an air motor has no in-water data): ~1.4 m/s top speed with the drag below. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Motor")
	float MaxThrustN = 20.0f;

	/** Motor spin-up / spin-down time constant, s. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Motor")
	float MotorTimeConstantS = 0.15f;

	/** RPM at full throttle, for the HUD and the propeller animation only. Estimate: 1000 KV x the
	 *  ~5.5 V the ESC gets = 5500 RPM unloaded, ~5000 with the prop (not measured). */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Motor")
	float MotorMaxRpm = 5000.0f;

	//~ Pan / tilt servos (aim the thruster) -------------------------------------------------

	/** Pulse that points the thruster straight back. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	float PanTrimUs = 1500.0f;

	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	float TiltTrimUs = 1500.0f;

	/** Deflection at trim +/- 500 us, degrees. Bench 2026-12-06: both HS-422s turn 10 us per degree
	 *  (900-2100 us = 120 deg, as the spec says), so 50 deg per 500 us, assuming the gimbal turns the
	 *  thruster 1:1 with the servo horn. The gimbal's mechanical limits are not known yet. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	float PanMaxDeg = 50.0f;

	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	float TiltMaxDeg = 50.0f;

	/** Servo speed, deg/s (a hobby servo: ~60 deg in 0.2 s). */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	float ServoSlewDegS = 300.0f;

	/**
	 * Sign convention the controller must use: pan above trim turns the AUV RIGHT (+yaw), tilt
	 * above trim pitches the nose UP. Flip these if the chassis servos are mounted the other way.
	 */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	bool bInvertPan = false;

	UPROPERTY(EditAnywhere, Category = "MAVLink|Servos")
	bool bInvertTilt = false;

	//~ Hull (1.2 m x 0.3 m cylinder, neutrally buoyant) -------------------------------------

	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float MassKg = 15.0f;

	/** Thruster distance behind the centre of mass, m. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float ThrusterArmM = 0.70f;

	/** Yaw / pitch moments of inertia, kg m^2 (~ m L^2 / 12). */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float InertiaYawPitch = 1.8f;

	/** Quadratic drag per body axis (forward, right, up), N / (m/s)^2: 0.5 rho Cd A. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	FVector DragQuad = FVector(10.0, 120.0, 120.0);

	/** Linear drag per body axis, N / (m/s) (keeps slow motion from coasting forever). */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	FVector DragLinear = FVector(2.0, 20.0, 20.0);

	/** Rotational damping, N m / (rad/s) and N m / (rad/s)^2. */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float RotDampLinear = 3.0f;

	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float RotDampQuad = 2.0f;

	/** Righting moment at 90 deg pitch, N m (centre of mass ~2 cm under the centre of buoyancy). */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float PitchRestoreNm = 3.0f;

	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float MaxPitchDeg = 60.0f;

	/** Integration step, s (fixed, whatever the frame rate). */
	UPROPERTY(EditAnywhere, Category = "MAVLink|Hull")
	float PhysicsStepS = 0.005f;

	//~ Live state (game thread) --------------------------------------------------------------

	/** Last SERVO_OUTPUT_RAW, us (0 = no pulse). */
	int32 MotorUs = 0, PanUs = 0, TiltUs = 0;
	/** Actuators as the model has them now: servo angles (deg) and throttle 0..1 after the spin-up lag. */
	float PanDeg = 0.f, TiltDeg = 0.f, Throttle = 0.f;
	float ThrustN() const { return MaxThrustN * Throttle * Throttle; }
	float MotorRpm() const { return MotorMaxRpm * Throttle; }

	/** Board side, from its HEARTBEAT / NAMED_VALUE_INT / STATUSTEXT. */
	int32 BoardState = RWBoardFsm::Unknown;
	bool bBoardArmed = false;
	int32 BoardPatch = -1, BoardPatchesDone = 0, BoardPatchesTotal = 0;
	FString BoardText;

	/** Cheat-mode input: the aim point (world cm), heading (deg, Unreal yaw) and speed (cm/s). */
	bool bHasTarget = false;
	FVector TargetCm = FVector::ZeroVector;
	float TargetYawDeg = 0.f, TargetSpeedCms = 0.f;

	/** Body rates the physics model keeps (deg/s). */
	float YawRateDegS = 0.f, PitchRateDegS = 0.f;

	uint32 RxPackets = 0, TxPackets = 0, RxBadCrc = 0, CommandAcks = 0;

	//~ API -----------------------------------------------------------------------------------

	/** Open the UDP socket to BoardHost:BoardPort (-mavlink=, -mavdrive= read here). False on failure (logged). */
	bool Open();
	void Close();
	bool IsOpen() const { return Socket != nullptr; }

	/** Receive everything waiting, then publish the pose the sender thread streams (state at SendRateHz, heartbeat 1 Hz). */
	void Pump(float Dt, const FVector& LocationCm, const FRotator& Rotation, const FVector& VelocityCms);

	/** COMMAND_LONG to the board. */
	void SendArm(bool bArm);
	void SendMissionStart();

	/** Seconds since the last packet of each kind (huge when never). */
	double SinceHeartbeat() const;
	double SincePulses() const;
	double SinceTarget() const;
	bool IsBoardAlive() const { return SinceHeartbeat() < 2.0; }
	bool HasFreshTarget() const { return bHasTarget && SinceTarget() < TargetTimeoutS; }

	/** Servo slew + motor lag toward the latest pulses (no pulses for PulseTimeoutS = motor off). Both modes. */
	void UpdateActuators(float Dt);

	/** Physics mode: advance the rigid body by Dt from the actuators. In/out: rotation, velocity (cm/s). */
	void StepPhysics(float Dt, FRotator& InOutRotation, FVector& InOutVelocityCms);

	/** "MAVLINK 127.0.0.1:14550  SURVEY  armed  3/9  |  motor 1180 us 2.1 N  pan +6 deg  tilt -2 deg" */
	FString StatusLine() const;

	/** "127.0.0.1:14550" as opened. */
	FString PeerText() const { return PeerString; }

protected:
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	friend class FMavStateSender;
	/** Sender thread body: one state (+ heartbeat each second) if the pose is fresh. */
	void SendStateNow(bool bHeartbeat);
	void Receive();
	void HandleMessage(uint32 MsgId, const uint8* Payload);
	void SendPayload(uint32 MsgId, const uint8* Payload);
	void SendCommand(uint16 Command, float Param1);
	double Now() const;
	float PulseToAngle(int32 Us, float TrimUs, float MaxDeg, bool bInvert) const;

	FSocket* Socket = nullptr;
	TSharedPtr<FInternetAddr> Peer;
	FString PeerString;
	uint8 TxSeq = 0;
	double OpenedAt = 0.0;
	double LastHeartbeatRx = -1.0, LastPulsesRx = -1.0, LastTargetRx = -1.0;
	double PhysicsAccum = 0.0;
	bool bWarnedSendFail = false;

	/** Pack + SendTo from two threads (commands: game thread; state: sender thread). */
	FCriticalSection SendLock;
	/** The pose the sender streams, published every frame by Pump. */
	FCriticalSection PoseLock;
	FVector PoseLoc = FVector::ZeroVector, PoseVel = FVector::ZeroVector;
	FRotator PoseRot = FRotator::ZeroRotator;
	float PoseYawRate = 0.f, PosePitchRate = 0.f;
	double PoseAt = -1.0;
	FMavStateSender* Sender = nullptr;
	FRunnableThread* SenderThread = nullptr;
};
