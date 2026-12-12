// ReefWatchSim.

#include "MavlinkDriveComponent.h"
#include "ReefWatchSim.h"
#include "MavlinkLite.h"

#include "Sockets.h"
#include "SocketSubsystem.h"
#include "IPAddress.h"
#include "AddressInfoTypes.h"
#include "HAL/PlatformTime.h"
#include "HAL/PlatformProcess.h"
#include "HAL/Runnable.h"
#include "HAL/RunnableThread.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/IConsoleManager.h"

const TCHAR* RWBoardFsm::Name(int32 State)
{
	switch (State)
	{
	case Disarmed:  return TEXT("DISARMED");
	case Idle:      return TEXT("IDLE");
	case Descend:   return TEXT("DESCEND");
	case PickPatch: return TEXT("PICK_PATCH");
	case Transit:   return TEXT("TRANSIT");
	case Survey:    return TEXT("SURVEY");
	case Evaluate:  return TEXT("EVALUATE");
	case Done:      return TEXT("DONE");
	case Failsafe:  return TEXT("FAILSAFE");
	default:        return TEXT("?");
	}
}

/** Streams the vehicle state at SendRateHz, independent of the frame rate. */
class FMavStateSender : public FRunnable
{
public:
	explicit FMavStateSender(UMavlinkDriveComponent* InOwner) : Owner(InOwner) {}

	virtual uint32 Run() override
	{
		const double Period = 1.0 / FMath::Clamp(static_cast<double>(Owner->SendRateHz), 5.0, 200.0);
		double Next = FPlatformTime::Seconds(), NextHeartbeat = Next;
		while (!bStop)
		{
			const double Now = FPlatformTime::Seconds();
			if (Now >= Next)
			{
				const bool bHeartbeat = Now >= NextHeartbeat;
				Owner->SendStateNow(bHeartbeat);
				if (bHeartbeat)
				{
					NextHeartbeat = Now + 1.0;
				}
				Next += Period;
				if (Next < Now)
				{
					Next = Now + Period;          // fell behind: skip, do not burst
				}
			}
			FPlatformProcess::SleepNoStats(static_cast<float>(FMath::Clamp(Next - FPlatformTime::Seconds(), 0.0005, 0.005)));
		}
		return 0;
	}

	virtual void Stop() override { bStop = true; }

	FThreadSafeBool bStop = false;

private:
	UMavlinkDriveComponent* Owner;
};

UMavlinkDriveComponent::UMavlinkDriveComponent()
{
	PrimaryComponentTick.bCanEverTick = false;     // AAUVPawn::Tick drives it (receive -> move -> send)
}

double UMavlinkDriveComponent::Now() const
{
	return FPlatformTime::Seconds();
}

double UMavlinkDriveComponent::SinceHeartbeat() const { return LastHeartbeatRx < 0.0 ? 1e9 : Now() - LastHeartbeatRx; }
double UMavlinkDriveComponent::SincePulses() const { return LastPulsesRx < 0.0 ? 1e9 : Now() - LastPulsesRx; }
double UMavlinkDriveComponent::SinceTarget() const { return LastTargetRx < 0.0 ? 1e9 : Now() - LastTargetRx; }

bool UMavlinkDriveComponent::Open()
{
	Close();

	// -mavlink=HOST[:PORT] (IPv6 in brackets: [fe80::1%21]:14550), -mavdrive=cheat|physics
	const TCHAR* Cmd = FCommandLine::Get();
	FString Spec;
	if (FParse::Value(Cmd, TEXT("mavlink="), Spec, /*bShouldStopOnSeparator=*/true) && !Spec.IsEmpty())
	{
		FString Host = Spec, PortText;
		if (Spec.StartsWith(TEXT("[")))
		{
			int32 CloseIdx = INDEX_NONE;
			if (Spec.FindChar(TEXT(']'), CloseIdx))
			{
				Host = Spec.Mid(1, CloseIdx - 1);
				if (Spec.IsValidIndex(CloseIdx + 1) && Spec[CloseIdx + 1] == TEXT(':'))
				{
					PortText = Spec.Mid(CloseIdx + 2);
				}
			}
		}
		else
		{
			int32 FirstColon = INDEX_NONE, LastColon = INDEX_NONE;
			Spec.FindChar(TEXT(':'), FirstColon);
			Spec.FindLastChar(TEXT(':'), LastColon);
			if (FirstColon != INDEX_NONE && FirstColon == LastColon)   // host:port (one colon = not bare IPv6)
			{
				Host = Spec.Left(FirstColon);
				PortText = Spec.Mid(FirstColon + 1);
			}
		}
		BoardHost = Host;
		if (PortText.IsNumeric())
		{
			BoardPort = FCString::Atoi(*PortText);
		}
	}
	FString Drive;
	if (FParse::Value(Cmd, TEXT("mavdrive="), Drive))
	{
		DriveMode = Drive.StartsWith(TEXT("phys"), ESearchCase::IgnoreCase) ? EMavDriveMode::Physics : EMavDriveMode::Cheat;
	}

	ISocketSubsystem* SS = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (SS == nullptr)
	{
		UE_LOG(LogCoralAUV, Error, TEXT("MAVLink: no socket subsystem"));
		return false;
	}
	// getaddrinfo: IPv4, IPv6 (keeps a %scope), or a host name. Unreal resolves no IPv6 at all
	// unless net.DisableIPv6 is 0 (default 1); the board may only have an IPv6 link-local address.
	if (BoardHost.Contains(TEXT(":")))
	{
		if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(TEXT("net.DisableIPv6")))
		{
			V->Set(0, ECVF_SetByCode);
			UE_LOG(LogCoralAUV, Log, TEXT("MAVLink: IPv6 board address - net.DisableIPv6 set to 0"));
		}
	}
	const FAddressInfoResult Res = SS->GetAddressInfo(*BoardHost, *FString::FromInt(BoardPort), EAddressInfoFlags::Default,
		NAME_None, ESocketType::SOCKTYPE_Datagram);
	if (Res.Results.Num() == 0)
	{
		UE_LOG(LogCoralAUV, Error, TEXT("MAVLink: cannot resolve board address '%s' (error %d)"), *BoardHost, int32(Res.ReturnCode));
		return false;
	}
	Peer = Res.Results[0].Address->Clone();
	Peer->SetPort(BoardPort);
	const FName Proto = Peer->GetProtocolType();

	Socket = SS->CreateSocket(NAME_DGram, TEXT("ReefWatch MAVLink"), Proto);
	if (Socket == nullptr)
	{
		UE_LOG(LogCoralAUV, Error, TEXT("MAVLink: cannot create a UDP socket"));
		return false;
	}
	Socket->SetNonBlocking(true);
	int32 Actual = 0;
	Socket->SetReceiveBufferSize(256 * 1024, Actual);
	TSharedRef<FInternetAddr> Local = SS->CreateInternetAddr(Proto);
	Local->SetAnyAddress();
	Local->SetPort(0);                              // any local port: the board answers the sender
	if (!Socket->Bind(*Local))
	{
		UE_LOG(LogCoralAUV, Error, TEXT("MAVLink: cannot bind a local UDP port"));
		Close();
		return false;
	}

	PeerString = Peer->ToString(true);
	OpenedAt = Now();
	LastHeartbeatRx = LastPulsesRx = LastTargetRx = -1.0;
	PoseAt = -1.0;                                  // nothing is sent before the first Pump
	BoardState = RWBoardFsm::Unknown;
	Sender = new FMavStateSender(this);
	SenderThread = FRunnableThread::Create(Sender, TEXT("ReefWatchMavSender"), 64 * 1024, TPri_AboveNormal);
	UE_LOG(LogCoralAUV, Log, TEXT("MAVLink: vehicle link to the board at %s (local port %d), drive mode %s"),
		*PeerString, Socket->GetPortNo(), DriveMode == EMavDriveMode::Physics ? TEXT("PHYSICS (pulses -> thrust)") : TEXT("CHEAT (fly the aim point)"));
	return true;
}

void UMavlinkDriveComponent::Close()
{
	if (SenderThread)
	{
		SenderThread->Kill(/*bShouldWait=*/true);   // calls Stop(), joins
		delete SenderThread;
		SenderThread = nullptr;
	}
	delete Sender;
	Sender = nullptr;
	if (Socket)
	{
		Socket->Close();
		if (ISocketSubsystem* SS = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM))
		{
			SS->DestroySocket(Socket);
		}
		Socket = nullptr;
	}
}

void UMavlinkDriveComponent::EndPlay(const EEndPlayReason::Type Reason)
{
	Close();
	Super::EndPlay(Reason);
}

//~ Receive ---------------------------------------------------------------------------------

void UMavlinkDriveComponent::Receive()
{
	ISocketSubsystem* SS = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (Socket == nullptr || SS == nullptr)
	{
		return;
	}
	TSharedRef<FInternetAddr> From = SS->CreateInternetAddr(Peer->GetProtocolType());
	uint8 Buf[2048];
	RWMav::FParser Parser;
	RWMav::FMessage Msg;
	for (int32 Guard = 0; Guard < 1000; ++Guard)       // drain what arrived since the last frame
	{
		int32 Read = 0;
		if (!Socket->RecvFrom(Buf, sizeof(Buf), Read, *From) || Read <= 0)
		{
			break;
		}
		++RxPackets;
		Parser.Reset();                               // one datagram = whole packets
		for (int32 i = 0; i < Read; ++i)
		{
			if (Parser.Push(Buf[i], Msg))
			{
				HandleMessage(Msg.MsgId, Msg.Payload);
			}
		}
		RxBadCrc += Parser.BadCrc;
		Parser.BadCrc = 0;
	}
}

void UMavlinkDriveComponent::HandleMessage(uint32 MsgId, const uint8* P)
{
	const double T = Now();
	switch (MsgId)
	{
	case RWMav::MSG_SERVO_OUTPUT_RAW:
	{
		const RWMav::FServoOutputRaw S = RWMav::DecodeServoOutputRaw(P);
		MotorUs = S.Servo[0];
		PanUs = S.Servo[1];
		TiltUs = S.Servo[2];
		LastPulsesRx = T;
		break;
	}
	case RWMav::MSG_POSITION_TARGET_LOCAL_NED:
	{
		const RWMav::FPositionTargetLocalNed Tg = RWMav::DecodePositionTargetLocalNed(P);
		TargetCm = FVector(Tg.X * 100.0, Tg.Y * 100.0, -Tg.Z * 100.0);
		TargetYawDeg = FMath::RadiansToDegrees(Tg.Yaw);
		TargetSpeedCms = FMath::Sqrt(Tg.Vx * Tg.Vx + Tg.Vy * Tg.Vy + Tg.Vz * Tg.Vz) * 100.0f;
		bHasTarget = true;
		LastTargetRx = T;
		break;
	}
	case RWMav::MSG_HEARTBEAT:
	{
		const RWMav::FHeartbeat H = RWMav::DecodeHeartbeat(P);
		const int32 NewState = static_cast<int32>(H.CustomMode);
		const bool bNewArmed = (H.BaseMode & RWMav::MAV_MODE_FLAG_SAFETY_ARMED) != 0;
		if (NewState != BoardState || bNewArmed != bBoardArmed)
		{
			UE_LOG(LogCoralAUV, Log, TEXT("MAVLink: board %s%s"), RWBoardFsm::Name(NewState), bNewArmed ? TEXT(" (armed)") : TEXT(""));
		}
		if (LastHeartbeatRx < 0.0)
		{
			UE_LOG(LogCoralAUV, Log, TEXT("MAVLink: board control process answering after %.1f s"), T - OpenedAt);
		}
		BoardState = NewState;
		bBoardArmed = bNewArmed;
		LastHeartbeatRx = T;
		break;
	}
	case RWMav::MSG_NAMED_VALUE_INT:
	{
		const RWMav::FNamedValueInt V = RWMav::DecodeNamedValueInt(P);
		const FString Name = UTF8_TO_TCHAR(V.Name);
		if (Name == TEXT("patch")) { BoardPatch = V.Value; }
		else if (Name == TEXT("done")) { BoardPatchesDone = V.Value; }
		else if (Name == TEXT("total")) { BoardPatchesTotal = V.Value; }
		break;
	}
	case RWMav::MSG_STATUSTEXT:
	{
		const RWMav::FStatusText S = RWMav::DecodeStatusText(P);
		BoardText = UTF8_TO_TCHAR(S.Text);
		UE_LOG(LogCoralAUV, Log, TEXT("MAVLink: board says \"%s\""), *BoardText);
		// "FSM SURVEY 3/9": the state change arrives here at once, the heartbeat only once a second
		TArray<FString> Parts;
		BoardText.ParseIntoArrayWS(Parts);
		if (Parts.Num() >= 2 && Parts[0] == TEXT("FSM"))
		{
			for (int32 s = RWBoardFsm::Disarmed; s <= RWBoardFsm::Failsafe; ++s)
			{
				if (Parts[1] == RWBoardFsm::Name(s))
				{
					BoardState = s;
				}
			}
			FString Done, Total;
			if (Parts.Num() >= 3 && Parts[2].Split(TEXT("/"), &Done, &Total) && Done.IsNumeric() && Total.IsNumeric())
			{
				BoardPatchesDone = FCString::Atoi(*Done);
				BoardPatchesTotal = FCString::Atoi(*Total);
			}
		}
		break;
	}
	case RWMav::MSG_COMMAND_ACK:
		++CommandAcks;
		break;
	default:
		break;
	}
}

//~ Send ------------------------------------------------------------------------------------

void UMavlinkDriveComponent::SendPayload(uint32 MsgId, const uint8* Payload)
{
	FScopeLock Lock(&SendLock);
	if (Socket == nullptr || !Peer.IsValid())
	{
		return;
	}
	uint8 Pkt[RWMav::MAX_PACKET];
	const int32 N = RWMav::Pack(Pkt, TxSeq, static_cast<uint8>(SystemId), 1, MsgId, Payload);
	int32 Sent = 0;
	if (N > 0 && Socket->SendTo(Pkt, N, Sent, *Peer))
	{
		++TxPackets;
	}
	else if (!bWarnedSendFail)
	{
		bWarnedSendFail = true;
		UE_LOG(LogCoralAUV, Warning, TEXT("MAVLink: send to %s failed (network down?) - retrying silently"), *PeerString);
	}
}

void UMavlinkDriveComponent::SendCommand(uint16 Command, float Param1)
{
	uint8 Pl[RWMav::MAX_PAYLOAD];
	RWMav::EncodeCommandLong(Pl, 1, 1, Command, Param1);
	SendPayload(RWMav::MSG_COMMAND_LONG, Pl);
}

void UMavlinkDriveComponent::SendArm(bool bArm)
{
	SendCommand(RWMav::CMD_COMPONENT_ARM_DISARM, bArm ? 1.0f : 0.0f);
}

void UMavlinkDriveComponent::SendMissionStart()
{
	SendCommand(RWMav::CMD_MISSION_START, 0.0f);
}

void UMavlinkDriveComponent::Pump(float Dt, const FVector& Loc, const FRotator& Rot, const FVector& Vel)
{
	if (Socket == nullptr)
	{
		return;
	}
	Receive();
	FScopeLock Lock(&PoseLock);
	PoseLoc = Loc;
	PoseRot = Rot;
	PoseVel = Vel;
	PoseYawRate = YawRateDegS;
	PosePitchRate = PitchRateDegS;
	PoseAt = Now();
}

void UMavlinkDriveComponent::SendStateNow(bool bHeartbeat)
{
	FVector Loc, Vel;
	FRotator Rot;
	float YawRate, PitchRate;
	double At;
	{
		FScopeLock Lock(&PoseLock);
		Loc = PoseLoc; Vel = PoseVel; Rot = PoseRot; YawRate = PoseYawRate; PitchRate = PosePitchRate; At = PoseAt;
	}
	if (At < 0.0 || Now() - At > StalePoseS)
	{
		return;                                       // no pose yet, or the game thread hangs: let the board fail safe
	}
	const uint32 Ms = static_cast<uint32>((Now() - OpenedAt) * 1000.0);
	uint8 Pl[RWMav::MAX_PAYLOAD];
	// ATTITUDE first: the board pairs each LOCAL_POSITION_NED with the latest attitude
	RWMav::EncodeAttitude(Pl, Ms, FMath::DegreesToRadians(Rot.Roll), FMath::DegreesToRadians(Rot.Pitch),
		FMath::DegreesToRadians(FRotator::NormalizeAxis(Rot.Yaw)), 0.0f,
		FMath::DegreesToRadians(PitchRate), FMath::DegreesToRadians(YawRate));
	SendPayload(RWMav::MSG_ATTITUDE, Pl);
	RWMav::EncodeLocalPositionNed(Pl, Ms, Loc.X * 0.01f, Loc.Y * 0.01f, -Loc.Z * 0.01f,
		Vel.X * 0.01f, Vel.Y * 0.01f, -Vel.Z * 0.01f);
	SendPayload(RWMav::MSG_LOCAL_POSITION_NED, Pl);
	if (bHeartbeat)
	{
		RWMav::EncodeHeartbeat(Pl, RWMav::MAV_TYPE_SUBMARINE, RWMav::MAV_AUTOPILOT_INVALID, 0, 0, RWMav::MAV_STATE_ACTIVE);
		SendPayload(RWMav::MSG_HEARTBEAT, Pl);
	}
}

//~ Actuators + physics ---------------------------------------------------------------------

float UMavlinkDriveComponent::PulseToAngle(int32 Us, float TrimUs, float MaxDeg, bool bInvert) const
{
	if (Us <= 0)
	{
		return TNumericLimits<float>::Max();         // no pulse: the servo holds where it is
	}
	const float A = FMath::Clamp((static_cast<float>(Us) - TrimUs) / 500.0f, -1.0f, 1.0f) * MaxDeg;
	return bInvert ? -A : A;
}

void UMavlinkDriveComponent::UpdateActuators(float Dt)
{
	const bool bFresh = SincePulses() < PulseTimeoutS;
	// ESC: no pulse (0, or the link went quiet) = stop; under the deadband = stop
	float Cmd = 0.0f;
	if (bFresh && MotorUs > 0 && MotorUs > MotorDeadbandUs)
	{
		Cmd = FMath::Clamp((static_cast<float>(MotorUs) - MotorDeadbandUs) / FMath::Max(MotorFullUs - MotorDeadbandUs, 1.0f), 0.0f, 1.0f);
	}
	Throttle += (Cmd - Throttle) * (1.0f - FMath::Exp(-Dt / FMath::Max(MotorTimeConstantS, 1e-3f)));

	const float MaxStep = ServoSlewDegS * Dt;
	if (bFresh)
	{
		const float PanCmd = PulseToAngle(PanUs, PanTrimUs, PanMaxDeg, bInvertPan);
		const float TiltCmd = PulseToAngle(TiltUs, TiltTrimUs, TiltMaxDeg, bInvertTilt);
		if (PanCmd != TNumericLimits<float>::Max())
		{
			PanDeg += FMath::Clamp(PanCmd - PanDeg, -MaxStep, MaxStep);
		}
		if (TiltCmd != TNumericLimits<float>::Max())
		{
			TiltDeg += FMath::Clamp(TiltCmd - TiltDeg, -MaxStep, MaxStep);
		}
	}
}

void UMavlinkDriveComponent::StepPhysics(float Dt, FRotator& Rot, FVector& VelCms)
{
	// Fixed-step semi-implicit Euler, SI units inside. Body axes as Unreal's: X forward, Y right, Z up.
	// One thruster ThrusterArmM behind the centre of mass, its force direction turned by the servos:
	//   F_body = T (cos p cos t, -sin p cos t, -sin t)
	// so pan p > 0 pushes the tail LEFT (nose turns right, +yaw) and tilt t > 0 pushes the tail DOWN
	// (nose up, +pitch). Roll is held at 0 (a keel-weighted hull; a sim simplification).
	PhysicsAccum += Dt;
	const double H = FMath::Clamp(static_cast<double>(PhysicsStepS), 0.001, 0.02);
	int32 Steps = 0;
	FVector V = VelCms * 0.01;                         // m/s
	double Yaw = Rot.Yaw, Pitch = Rot.Pitch;           // deg
	double WYaw = FMath::DegreesToRadians(YawRateDegS), WPitch = FMath::DegreesToRadians(PitchRateDegS);   // rad/s
	while (PhysicsAccum >= H && Steps < 200)
	{
		PhysicsAccum -= H;
		++Steps;
		UpdateActuators(static_cast<float>(H));
		const double T = ThrustN();
		const double P = FMath::DegreesToRadians(PanDeg), Tl = FMath::DegreesToRadians(TiltDeg);
		const FVector Fthrust(T * FMath::Cos(P) * FMath::Cos(Tl), -T * FMath::Sin(P) * FMath::Cos(Tl), -T * FMath::Sin(Tl));
		const double TauYaw = ThrusterArmM * T * FMath::Sin(P) * FMath::Cos(Tl);
		const double TauPitch = ThrusterArmM * T * FMath::Sin(Tl);

		const FRotationMatrix R(FRotator(Pitch, Yaw, 0.0));
		const FVector Vb = R.InverseTransformVector(V);
		const FVector Drag(
			-(DragLinear.X * Vb.X + DragQuad.X * Vb.X * FMath::Abs(Vb.X)),
			-(DragLinear.Y * Vb.Y + DragQuad.Y * Vb.Y * FMath::Abs(Vb.Y)),
			-(DragLinear.Z * Vb.Z + DragQuad.Z * Vb.Z * FMath::Abs(Vb.Z)));
		V += R.TransformVector(Fthrust + Drag) * (H / FMath::Max(MassKg, 0.1f));

		const double I = FMath::Max(InertiaYawPitch, 0.01f);
		WYaw += (TauYaw - RotDampLinear * WYaw - RotDampQuad * WYaw * FMath::Abs(WYaw)) / I * H;
		WPitch += (TauPitch - RotDampLinear * WPitch - RotDampQuad * WPitch * FMath::Abs(WPitch)
			- PitchRestoreNm * FMath::Sin(FMath::DegreesToRadians(Pitch))) / I * H;
		Yaw += FMath::RadiansToDegrees(WYaw) * H;
		Pitch += FMath::RadiansToDegrees(WPitch) * H;
		if (FMath::Abs(Pitch) > MaxPitchDeg)
		{
			Pitch = FMath::Clamp(Pitch, -static_cast<double>(MaxPitchDeg), static_cast<double>(MaxPitchDeg));
			WPitch = 0.0;
		}
	}
	VelCms = V * 100.0;
	Rot = FRotator(Pitch, FRotator::NormalizeAxis(Yaw), 0.0);
	YawRateDegS = FMath::RadiansToDegrees(WYaw);
	PitchRateDegS = FMath::RadiansToDegrees(WPitch);
}

FString UMavlinkDriveComponent::StatusLine() const
{
	if (!IsOpen())
	{
		return TEXT("MAVLINK closed");
	}
	const FString Board = IsBoardAlive()
		? FString::Printf(TEXT("%s%s  %d/%d"), RWBoardFsm::Name(BoardState), bBoardArmed ? TEXT(" armed") : TEXT(""), BoardPatchesDone, BoardPatchesTotal)
		: FString::Printf(TEXT("no board at %s"), *PeerString);
	const FString Pulses = SincePulses() < PulseTimeoutS
		? FString::Printf(TEXT("motor %d us %.1f N  pan %+.0f  tilt %+.0f deg"), MotorUs, ThrustN(), PanDeg, TiltDeg)
		: FString(TEXT("no pulses"));
	return FString::Printf(TEXT("MAVLINK %s  %s  |  %s"),
		DriveMode == EMavDriveMode::Physics ? TEXT("PHYSICS") : TEXT("CHEAT"), *Board, *Pulses);
}
