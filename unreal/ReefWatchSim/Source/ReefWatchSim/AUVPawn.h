// ReefWatchSim.
//
// AAUVPawn - pilotable neutrally-buoyant AUV for the Tabuhan P1 3DGS reef.
// Metric project: 1 uu = 1 cm.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Pawn.h"
#include "AUVPawn.generated.h"

class USphereComponent;
class USceneComponent;
class UStaticMeshComponent;
class UCameraComponent;
class USceneCaptureComponent2D;
class USpringArmComponent;
class USpotLightComponent;
class UMaterialInterface;
class UMaterialInstanceDynamic;
class UStaticMesh;
class ULiveSegComponent;
class UCheckpointVideoComponent;
class UMavlinkDriveComponent;

UCLASS(Blueprintable, BlueprintType)
class REEFWATCHSIM_API AAUVPawn : public APawn
{
	GENERATED_BODY()

public:
	AAUVPawn();

	//~ Components ----------------------------------------------------------

	/** Root. Query-only sphere that blocks WorldStatic (the Proxy_Collision heightfield). */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<USphereComponent> CollisionSphere;

	/** Holds every visual mesh so the hull can be hidden in one call. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<USceneComponent> Body;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> Hull;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> Nose;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> RailLeft;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> RailRight;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TArray<TObjectPtr<UStaticMeshComponent>> Thrusters;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> CameraHousing;

	/**
	 * The real vehicle's single vectored thruster: the pan / tilt servos turn this gimbal, the
	 * motor spins the propeller. Shown (and animated from the board's pulses) once the MAVLink
	 * movement link is open; the four tail thrusters above are cosmetic.
	 */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<USceneComponent> ThrusterGimbal;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> VectorThruster;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UStaticMeshComponent> Propeller;

	/** The MAVLink movement link to the board's control process (-mavnav). */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UMavlinkDriveComponent> MavDrive;

	/** The AUV's own forward-looking camera. FOV 78 deg horizontal, 16:9. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UCameraComponent> PerceptionCamera;

	/** Shares PerceptionCamera's transform exactly; feeds ULiveSegComponent. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<USceneCaptureComponent2D> SegCapture;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<USpringArmComponent> ChaseArm;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UCameraComponent> ChaseCamera;

	/** Off by default; L toggles. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<USpotLightComponent> Headlight;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<ULiveSegComponent> LiveSeg;

	/** Video checkpoints on the survey route (-checkpoints=N, -checkpointclips=..., K on demand). */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "AUV|Components")
	TObjectPtr<UCheckpointVideoComponent> CheckpointVideo;

	//~ Tuning --------------------------------------------------------------

	/** Cruise speed, cm/s. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float MaxSpeed = 120.0f;

	/** Linear acceleration toward the target velocity, cm/s^2. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float Acceleration = 150.0f;

	/** Exponential velocity decay with no input, 1/s. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float LinearDamping = 1.5f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float BoostMultiplier = 2.5f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float SlowMultiplier = 0.35f;

	/** Peak yaw rate at full mouse deflection, deg/s per input unit. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float YawRateScale = 90.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float PitchRateScale = 70.0f;

	/** How fast the angular rate chases the input, 1/s (higher = snappier). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float AngularDamping = 6.0f;

	/**
	 * Pitch limit, degrees. **89, not 60**: the 2.5D health map only trusts a BLEACHED vote
	 * inside ~1.5 m (STAGE_B1 risk 4), and at the 1.2 m survey altitude a 60-degree limit puts
	 * the frame centre 3.8 m away and even the bottom row 2.0 m away - i.e. nothing votes.
	 * Nadir (-90) needs the limit above 90 to be reachable at all, so 89 is the practical
	 * survey limit; 90 exactly is the FRotator gimbal singularity and is deliberately avoided.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement", meta = (ClampMin = "5.0", ClampMax = "89.0"))
	float MaxPitchDegrees = 89.0f;

	/**
	 * false (default) = NON-inverted: pushing the mouse / trackpad forward (up) pitches the
	 * nose UP. true = classic flight-sim inverted.
	 * The `AUV_LookUp` ini mapping already carries a -1 on MouseY, so the pawn negates it
	 * again here; that double negation is what makes "up = up" the default.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	bool bInvertPitch = false;

	/** Radius of the query sphere, cm. Applied on construction. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Movement")
	float CollisionRadius = 35.0f;

	/** Horizontal FOV of both the perception camera and the segmentation capture. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Camera")
	float PerceptionFOV = 78.0f;

	/** Letterbox the perception view to 16:9 so it matches the capture exactly. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Camera")
	bool bConstrainPerceptionAspect = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Camera")
	float ChaseArmLength = 300.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Camera")
	float CameraBlendTime = 0.25f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Appearance")
	FLinearColor HullColor = FLinearColor(0.95f, 0.72f, 0.05f, 1.0f);

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Appearance")
	FLinearColor TrimColor = FLinearColor(0.05f, 0.05f, 0.06f, 1.0f);

	//~ Autopilot -----------------------------------------------------------
	// A scripted survey route, so the demo can be driven reproducibly (and from
	// Python) without a human on the keyboard. It feeds the SAME inertial model
	// and the same swept move as manual input, so collision behaves identically.

	/** P toggles. While true, keyboard/mouse movement input is ignored. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	bool bAutopilot = false;

	/** World-space waypoints, cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	TArray<FVector> AutopilotWaypoints;

	/**
	 * Optional per-waypoint look-at point (world cm). Where an entry exists the AUV
	 * aims its nose at it; otherwise it looks along the leg it is flying.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	TArray<FVector> AutopilotLookAt;

	/** Cruise speed along the route, cm/s (clamped to MaxSpeed). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	float AutopilotSpeed = 100.0f;

	/** Waypoint is "reached" inside this radius, cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	float AutopilotArriveRadius = 45.0f;

	/** Ease off the throttle inside this radius, cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	float AutopilotSlowRadius = 160.0f;

	/** How fast the hull swings onto the desired heading (RInterpTo speed). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	float AutopilotTurnSpeed = 1.6f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot")
	bool bAutopilotLoop = false;

	//~ Survey profile ------------------------------------------------------
	// The autopilot's job in Stage B2 is to build a health map, which means flying the
	// Stage-B1 survey geometry: low and looking down. Flying nose-first along the leg (the
	// old behaviour) points the camera at the horizon, where nothing is inside the 1.5 m
	// reliable-bleaching range and almost no ray reaches the reef at all.

	/** Hold a fixed downward pitch instead of aiming along the leg. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Survey")
	bool bAutopilotSurveyPitch = true;

	/** Survey pitch, degrees. -60 puts roughly the lower 2/3 of the frame inside 1.5 m at 1.2 m altitude. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Survey", meta = (ClampMin = "-89.0", ClampMax = "0.0"))
	float AutopilotSurveyPitchDegrees = -60.0f;

	/**
	 * Override each waypoint's Z with "this far above whatever is under the AUV", using a
	 * downward trace against the level's WorldStatic collision. Inert (waypoint Z is kept)
	 * wherever the trace misses - the reef proxy collision only covers the centre tiles.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Survey")
	bool bAutopilotHoldAltitude = true;

	/** Survey altitude above the reef, cm. Stage B1 simulated the whole plot at 120 cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Survey", meta = (ClampMin = "20.0"))
	float AutopilotAltitudeCm = 120.0f;

	/** How far down the altitude trace looks, cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Survey")
	float AutopilotAltitudeTraceCm = 1000.0f;

	/** Last measured altitude above the reef, cm; -1 when the trace found nothing. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV|Autopilot|Survey")
	float AltitudeAboveReefCm = -1.0f;

	/**
	 * Last world Z the altitude hold resolved (reef + AutopilotAltitudeCm). Kept so a trace
	 * that misses - a hole in the reef proxy collision, or flying outside it - carries on at
	 * the last good height instead of snapping the target back to the waypoint's stored Z
	 * every tick, which made the AUV porpoise across the boundary.
	 */
	UPROPERTY(BlueprintReadOnly, Category = "AUV|Autopilot|Survey")
	float LastAutopilotHoldZ = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "AUV|Autopilot|Survey")
	bool bHasAutopilotHoldZ = false;

	//~ Survey route --------------------------------------------------------
	// Where the autopilot's route comes from when nobody called SetAutopilotPath:
	//   1. SurveyRouteFile, a JSON waypoint list ({"waypoints": [[x, y, z], ...]}, world cm)
	//      generated offline from the health-map DEM (runtime/tools/make_survey_route.py), so
	//      every waypoint is DEM height + 1.2 m over the WHOLE plot; or, if that file is missing,
	//   2. a lawnmower generated here from the SurveyArea* parameters, with Z from a downward
	//      trace at build time and the live altitude hold while flying (the reef proxy
	//      collision only covers the centre tiles, so this fallback is coarser outside it).
	// Nothing Python is needed at runtime either way.

	/** Route file. Relative paths are resolved against the ReefWatchSim root (Project/../..). Empty = always generate. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route")
	FString SurveyRouteFile = TEXT("data/survey/tabuhan_p1_lawnmower.json");

	/** Generated-route area, world cm (min corner). Default: the DEM plot inset by 60 cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route")
	FVector2D SurveyAreaMin = FVector2D(-990.0, -490.0);

	/** Generated-route area, world cm (max corner). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route")
	FVector2D SurveyAreaMax = FVector2D(490.0, 990.0);

	/** Distance between lawnmower legs (stepped in +Y), cm. 120 cm gives full swath overlap at 1.2 m / pitch -60. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route", meta = (ClampMin = "20.0"))
	float SurveyLineSpacingCm = 120.0f;

	/** Waypoint step along a leg (legs run along +/-X), cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route", meta = (ClampMin = "20.0"))
	float SurveyStepCm = 150.0f;

	/** Generated route: waypoint Z where the build-time trace finds no collision (world cm; mean reef -500 + 120). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route")
	float SurveyFallbackZ = -380.0f;

	/** Cruise speed for a survey, cm/s (the 2026-09 health-map arms flew 50). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route", meta = (ClampMin = "5.0"))
	float SurveySpeed = 50.0f;

	/**
	 * Build the survey route (file, else generated), reset the health map and fly it at the
	 * survey profile (pitch AutopilotSurveyPitchDegrees, 1.2 m). bTeleportToStart puts the AUV
	 * on waypoint 0 facing down the first leg; otherwise it joins the route at the nearest
	 * waypoint. Console: `AutoSurvey` (teleports). Returns false if no route could be built.
	 */
	UFUNCTION(BlueprintCallable, Category = "AUV|Autopilot")
	bool StartSurvey(bool bTeleportToStart);

	/** Console command (~): start the survey from waypoint 0, as -autosurvey does. */
	UFUNCTION(Exec)
	void AutoSurvey();

	/**
	 * The start screen's Auto Survey: arm the same wait-then-fly sequence as -autosurvey (splats
	 * loaded and the detection server answering, then DelaySeconds, then waypoint 0 with a fresh
	 * map), without quitting at the end. -autosurveylimit=SEC still applies.
	 */
	void ArmAutoSurvey(float DelaySeconds);

	/** Drop a pending or running scripted survey (the menu's "Main menu"). */
	void CancelAutoSurvey();

	//~ Board-driven survey (board/docs/NAVIGATION.md) -----------------------------------
	// The KV260 decides where the AUV goes (a patch-by-patch lawnmower state machine) and sends
	// the waypoints back in NAV_COMMAND; the pawn flies them and acks each finished command in
	// NAV_DONE. -boardnav [-drop=random[:seed]|here] waits like -autosurvey (and for SERVER_INFO
	// "nav": true), drops the AUV, resets the map and flies what the board says.
	// -autosurveylimit= / -autosurveyquit / -autosurveydelay= / -autosurveymaxwait= apply.

	/** Console command (~): arm a board-driven survey now (waits until the board offers navigation). */
	UFUNCTION(Exec)
	void BoardNav();

	/** Arm the board-driven survey: the -autosurvey wait, then StartBoardNav(). */
	void ArmBoardNav(float DelaySeconds);

	/** A board-driven survey is pending or flying. */
	bool IsBoardNavMode() const { return bBoardNav && (bAutoSurveyPending || bAutoSurveyActive); }

	/** "BOARD NAV  SURVEY_PATCH  4/9  seq 7" for the HUD; empty when not in board-driven mode. */
	FString BoardNavStatusText() const;

	/** -drop=: "random" (default), "random:<seed>" or "here" (no teleport). */
	FString BoardNavDrop = TEXT("random");

	/** A drop never lands above this world Z, cm (the sea surface is z = 0). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|Autopilot|Route")
	float DropMaxZ = -60.0f;

	//~ MAVLink-driven survey (ReefWatch board/docs/CONTROL.md) ---------------------------
	// The board's control process (reefwatch_control) runs the mission FSM and guidance at 50 Hz
	// and sends PWM pulse widths (and its aim point) over MAVLink; the sim is the vehicle.
	//   -mavnav [-mavlink=HOST[:PORT]] [-mavdrive=cheat|physics] [-drop=random[:seed]|here]
	// waits for the splats and the board, drops the AUV, disarms (= a fresh mission), arms, starts,
	// and flies until the board says DONE. Cheat: fly the board's aim point. Physics: the pulses
	// drive the thruster model (needs a real controller on the board; today's stub holds still).
	// -autosurveylimit= / -autosurveyquit / -autosurveydelay= / -autosurveymaxwait= apply.
	// The CSG2 vision link keeps running beside it (health map); it is not needed to fly.

	/** Console command (~): arm a MAVLink-driven survey now. */
	UFUNCTION(Exec)
	void MavNav();

	void ArmMavNav(float DelaySeconds);

	/** A MAVLink-driven survey is pending or flying. */
	bool IsMavNavMode() const { return bMavNav && (bAutoSurveyPending || bAutoSurveyActive); }

	UMavlinkDriveComponent* GetMavDrive() const { return MavDrive; }

	/** Cheat mode: speed cap, cm/s (the board's speed setpoint is flown up to this). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV|MAVLink")
	float MavCheatMaxSpeed = 300.0f;

	/** Load SurveyRouteFile, else generate the lawnmower. Fills OutWaypoints; returns a short description. */
	UFUNCTION(BlueprintCallable, Category = "AUV|Autopilot")
	FString BuildSurveyRoute(TArray<FVector>& OutWaypoints, bool& bOutFromFile);

	/** Index of the waypoint currently being flown. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV|Autopilot")
	int32 AutopilotIndex = 0;

	/** Seconds since StartAutopilot(). */
	UPROPERTY(BlueprintReadOnly, Category = "AUV|Autopilot")
	float AutopilotElapsed = 0.0f;

	/** True once the last waypoint has been reached (and bAutopilotLoop is false). */
	UPROPERTY(BlueprintReadOnly, Category = "AUV|Autopilot")
	bool bAutopilotFinished = false;

	/** Replace the route. Empty LookAtTargets = look along the path. CruiseSpeed <= 0 keeps the current one. */
	UFUNCTION(BlueprintCallable, Category = "AUV|Autopilot")
	void SetAutopilotPath(const TArray<FVector>& Waypoints, const TArray<FVector>& LookAtTargets, float CruiseSpeed);

	UFUNCTION(BlueprintCallable, Category = "AUV|Autopilot")
	void StartAutopilot();

	UFUNCTION(BlueprintCallable, Category = "AUV|Autopilot")
	void StopAutopilot();

	UFUNCTION(BlueprintCallable, Category = "AUV|Autopilot")
	void ToggleAutopilot();

	//~ Live state ----------------------------------------------------------

	/** True = looking through PerceptionCamera, false = chase camera. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV|State")
	bool bPerceptionView = true;

	UPROPERTY(BlueprintReadOnly, Category = "AUV|State")
	bool bHeadlightOn = false;

	UPROPERTY(BlueprintReadOnly, Category = "AUV|State")
	FVector CurrentVelocity = FVector::ZeroVector;

	/** Current speed in cm/s (HUD readout). */
	UFUNCTION(BlueprintPure, Category = "AUV|State")
	float GetSpeedCmS() const { return CurrentVelocity.Size(); }

	UFUNCTION(BlueprintPure, Category = "AUV|State")
	ULiveSegComponent* GetLiveSeg() const { return LiveSeg; }

	//~ Actions -------------------------------------------------------------

	UFUNCTION(BlueprintCallable, Category = "AUV")
	void ToggleCameraView();

	UFUNCTION(BlueprintCallable, Category = "AUV")
	void ToggleHeadlight();

	UFUNCTION(BlueprintCallable, Category = "AUV")
	void CycleHudMode();

	/** H - show / hide the bottom-left health minimap. */
	UFUNCTION(BlueprintCallable, Category = "AUV")
	void ToggleMinimap();

	/** N - clear the server-side health map (sends RESET_MAP). */
	UFUNCTION(BlueprintCallable, Category = "AUV")
	void ResetHealthMap();

	/** B - show / hide the world health-map overlay plane. */
	UFUNCTION(BlueprintCallable, Category = "AUV")
	void ToggleWorldOverlay();

	/** Tab - full-screen health-map view on the HUD. */
	UFUNCTION(BlueprintCallable, Category = "AUV")
	void ToggleHealthMapView();

	/** K - play the next checkpoint video now (holds station); K again ends it early. */
	UFUNCTION(BlueprintCallable, Category = "AUV")
	void TriggerCheckpointVideo();

protected:
	virtual void BeginPlay() override;
	virtual void Tick(float DeltaSeconds) override;
	virtual void SetupPlayerInputComponent(UInputComponent* PlayerInputComponent) override;
	virtual void CalcCamera(float DeltaTime, FMinimalViewInfo& OutResult) override;

private:
	void OnMoveForward(float Value);
	void OnMoveRight(float Value);
	void OnMoveUp(float Value);
	void OnTurn(float Value);
	void OnLookUp(float Value);
	void OnBoostPressed();
	void OnBoostReleased();
	void OnSlowPressed();
	void OnSlowReleased();

	UStaticMeshComponent* MakeMesh(const FName Name, USceneComponent* Parent, UStaticMesh* Mesh,
		const FVector& Location, const FRotator& Rotation, const FVector& Scale, bool bTrim);

	void ApplyCameraSettings();

	float InputForward = 0.0f;
	float InputRight = 0.0f;
	float InputUp = 0.0f;
	float InputTurn = 0.0f;
	float InputLookUp = 0.0f;
	bool bBoost = false;
	bool bSlow = false;

	float YawRate = 0.0f;
	float PitchRate = 0.0f;

	//~ Unattended survey (-autosurvey [-autosurveylimit=SEC] [-autosurveyquit] [-autosurveydelay=SEC] [-autosurveymaxwait=SEC])
	void TickAutoSurvey(float Dt);
	void RequestQuit(const TCHAR* Why);
	bool bAutoSurveyPending = false;   // -autosurvey: start once the reef and the server are up
	bool bAutoSurveyActive = false;    // a survey started by -autosurvey / AutoSurvey is flying
	bool bAutoSurveyQuit = false;      // quit the game when it ends
	bool bQuitRequested = false;
	float AutoSurveyWait = 0.0f;       // seconds since BeginPlay while pending
	float AutoSurveyDelay = 5.0f;      // extra settle time once everything is ready
	float AutoSurveyMaxSeconds = 0.0f; // 0 = until the route is complete
	float AutoSurveyMaxWait = 120.0f;  // give up waiting for splats / server after this long
	float AutoSurveyReadyAt = -1.0f;
	float AutoSurveyEndGrace = 0.0f;
	/** The autopilot route is the survey StartSurvey built (P restarting it re-plans the checkpoints). */
	bool bRouteIsSurvey = false;

	//~ Board-driven survey (-boardnav / BoardNav) state
	/** Start flying for the board: drop, reset the map, NAV_DRIVE on. False if it cannot. */
	bool StartBoardNav();
	/** Active board-driven survey, every tick: adopt new commands, ack finished ones, end on DONE. */
	void TickBoardNav(float Dt);
	/** Stop the autopilot and begin the end grace (as -autosurvey ends). */
	void EndBoardNav(const TCHAR* Why);
	/** Teleport to the -drop= point inside SurveyAreaMin/Max. */
	void PlaceBoardNavDrop();
	bool bBoardNav = false;              // the pending / active scripted survey is board-driven
	bool bBoardNavEnding = false;        // DONE / time limit reached: hovering out the grace
	bool bBoardNavWaitLogged = false;
	int32 BoardNavFlownSeq = 0;          // seq of the command being flown (0 = none yet)
	int32 BoardNavIgnoreSeq = 0;         // commands of the previous mission up to this seq are stale
	int32 BoardNavIgnoreMission = 0;
	int32 BoardNavServerSerial = 0;      // SERVER_INFO serial at start (a new connection clears the guard)
	float BoardNavElapsed = 0.0f;        // flying time (checkpoint holds do not count): -autosurveylimit
	float BoardNavSinceStart = 0.0f;
	/** The accepted command, for the HUD. */
	FString BoardNavState;
	int32 BoardNavPatchesDone = 0;
	int32 BoardNavPatchesTotal = 0;

	//~ MAVLink-driven survey (-mavnav / MavNav) state
	bool StartMavNav();
	void TickMavNav(float Dt);
	void EndMavNav(const TCHAR* Why);
	/** Leave MAVLink mode: camera mount back to level (the link stays open, the board just sees a vehicle). */
	void StopMavNav();
	/** Turn the thruster gimbal / propeller from the actuator state. */
	void UpdateThrusterVisual(float Dt);
	bool bMavNav = false;                // the pending / active scripted survey is MAVLink-driven
	bool bMavNavEnding = false;
	bool bMavSawDisarmed = false;        // the fresh-mission disarm took effect
	bool bMavSawActive = false;          // the board flew in this run (so DONE means OUR mission ended)
	bool bMavWaitLogged = false;
	int32 MavPrevState = -1;
	int32 MavFailsafes = 0;
	float MavCommandTimer = 0.0f;
	float MavElapsed = 0.0f;
	float MavSinceStart = 0.0f;
	float PropellerRoll = 0.0f;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UMaterialInstanceDynamic>> DynamicMaterials;

	UPROPERTY(Transient)
	TObjectPtr<UMaterialInterface> BaseShapeMaterial;
};
