// ReefWatchSim.

#include "AUVPawn.h"
#include "ReefWatchSim.h"
#include "LiveSegComponent.h"
#include "CheckpointVideoComponent.h"
#include "MavlinkDriveComponent.h"
#include "AUVHUD.h"
#include "AUVGameMode.h"
#include "AUVPlayerController.h"
#include "HealthMapOverlayActor.h"
#include "EngineUtils.h"
#include "GameFramework/Volume.h"
#include "CollisionQueryParams.h"
#include "LCCActorBase.h"
#include "LCCComponentBase.h"

#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Math/RandomStream.h"
#include "Misc/Paths.h"
#include "Kismet/KismetSystemLibrary.h"

#include "Camera/CameraComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/SphereComponent.h"
#include "Components/SceneComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/SpotLightComponent.h"
#include "GameFramework/SpringArmComponent.h"
#include "GameFramework/PlayerController.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "Materials/MaterialInterface.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "UObject/ConstructorHelpers.h"

namespace
{
	/**
	 * Manual exposure + no motion blur / bloom, matching the `CaptureCam` settings
	 * documented in artifacts/reports/PHASE4_5_UNDERWATER_SCENE.md. The underwater
	 * look is produced by PPV_Underwater / M_UW_ImageFormation, which is calibrated
	 * against a FIXED camera gain - auto exposure would silently undo the physics.
	 */
	void ConfigureAUVPostProcess(FPostProcessSettings& PP)
	{
		PP.bOverride_AutoExposureMethod = true;
		PP.AutoExposureMethod = EAutoExposureMethod::AEM_Manual;
		PP.bOverride_AutoExposureBias = true;
		PP.AutoExposureBias = 0.0f;
		PP.bOverride_AutoExposureMinBrightness = true;
		PP.AutoExposureMinBrightness = 1.0f;
		PP.bOverride_AutoExposureMaxBrightness = true;
		PP.AutoExposureMaxBrightness = 1.0f;
		PP.bOverride_AutoExposureApplyPhysicalCameraExposure = true;
		PP.AutoExposureApplyPhysicalCameraExposure = false;
		PP.bOverride_MotionBlurAmount = true;
		PP.MotionBlurAmount = 0.0f;
		PP.bOverride_BloomIntensity = true;
		PP.BloomIntensity = 0.0f;
		PP.bOverride_VignetteIntensity = true;
		PP.VignetteIntensity = 0.0f;
	}
}

AAUVPawn::AAUVPawn()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PrePhysics;

	bUseControllerRotationPitch = false;
	bUseControllerRotationYaw = false;
	bUseControllerRotationRoll = false;
	bFindCameraComponentWhenViewTarget = false;
	AutoPossessPlayer = EAutoReceiveInput::Disabled;

	// The PlayerStart's own capsule uses the Pawn collision profile, so a pawn whose root
	// blocks anything overlaps it and the default "adjust if possible, else don't spawn"
	// policy REFUSES to spawn the AUV at PlayerStart_Reef. Always spawn: the start pose is
	// deliberate and is 1.5 m of clear water above the reef.
	SpawnCollisionHandlingMethod = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	// ---- root: query sphere that blocks WorldStatic (Proxy_Collision) ----
	CollisionSphere = CreateDefaultSubobject<USphereComponent>(TEXT("CollisionSphere"));
	CollisionSphere->InitSphereRadius(35.0f);
	CollisionSphere->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
	CollisionSphere->SetCollisionObjectType(ECC_Pawn);
	CollisionSphere->SetCollisionResponseToAllChannels(ECR_Ignore);
	CollisionSphere->SetCollisionResponseToChannel(ECC_WorldStatic, ECR_Block);
	// NOT WorldDynamic: the demo map's MarineSnow actor is a HierarchicalInstancedStaticMesh
	// with the BlockAllDynamic profile filling the whole water column, and blocking it pinned
	// the AUV at spawn (swept move hit every frame, net displacement zero).
	CollisionSphere->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Ignore);
	CollisionSphere->SetGenerateOverlapEvents(false);
	CollisionSphere->SetSimulatePhysics(false);
	CollisionSphere->SetEnableGravity(false);
	CollisionSphere->CanCharacterStepUpOn = ECB_No;
	RootComponent = CollisionSphere;

	Body = CreateDefaultSubobject<USceneComponent>(TEXT("Body"));
	Body->SetupAttachment(CollisionSphere);

	// ---- engine primitives ------------------------------------------------
	static ConstructorHelpers::FObjectFinder<UStaticMesh> CylinderMeshFinder(TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> SphereMeshFinder(TEXT("/Engine/BasicShapes/Sphere.Sphere"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> CubeMeshFinder(TEXT("/Engine/BasicShapes/Cube.Cube"));
	static ConstructorHelpers::FObjectFinder<UMaterialInterface> ShapeMatFinder(TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));

	UStaticMesh* CylinderMesh = CylinderMeshFinder.Succeeded() ? CylinderMeshFinder.Object : nullptr;
	UStaticMesh* SphereMesh = SphereMeshFinder.Succeeded() ? SphereMeshFinder.Object : nullptr;
	UStaticMesh* CubeMesh = CubeMeshFinder.Succeeded() ? CubeMeshFinder.Object : nullptr;
	BaseShapeMaterial = ShapeMatFinder.Succeeded() ? ShapeMatFinder.Object : nullptr;

	// Engine primitives are 100 uu; the reef is metric (1 uu = 1 cm).
	// Hull: 120 cm long along +X, 30 cm diameter. Cylinder's long axis is local Z,
	// so pitch -90 maps local Z onto world +X.
	Hull = MakeMesh(TEXT("Hull"), Body, CylinderMesh,
		FVector(0.f, 0.f, 0.f), FRotator(-90.f, 0.f, 0.f), FVector(0.30f, 0.30f, 1.20f), false);

	Nose = MakeMesh(TEXT("Nose"), Body, SphereMesh,
		FVector(60.f, 0.f, 0.f), FRotator::ZeroRotator, FVector(0.30f), false);

	RailLeft = MakeMesh(TEXT("RailLeft"), Body, CubeMesh,
		FVector(-5.f, -20.f, -14.f), FRotator::ZeroRotator, FVector(0.90f, 0.03f, 0.03f), true);

	RailRight = MakeMesh(TEXT("RailRight"), Body, CubeMesh,
		FVector(-5.f, 20.f, -14.f), FRotator::ZeroRotator, FVector(0.90f, 0.03f, 0.03f), true);

	// Four tail thrusters, 18 cm long, 10 cm diameter.
	static const FVector ThrusterOffsets[4] = {
		FVector(-66.f,  14.f,  14.f),
		FVector(-66.f, -14.f,  14.f),
		FVector(-66.f,  14.f, -14.f),
		FVector(-66.f, -14.f, -14.f)
	};
	static const TCHAR* ThrusterNames[4] = { TEXT("Thruster0"), TEXT("Thruster1"), TEXT("Thruster2"), TEXT("Thruster3") };
	for (int32 i = 0; i < 4; ++i)
	{
		UStaticMeshComponent* T = MakeMesh(ThrusterNames[i], Body, CylinderMesh,
			ThrusterOffsets[i], FRotator(-90.f, 0.f, 0.f), FVector(0.10f, 0.10f, 0.18f), true);
		Thrusters.Add(T);
	}

	CameraHousing = MakeMesh(TEXT("CameraHousing"), Body, CubeMesh,
		FVector(64.f, 0.f, 10.f), FRotator::ZeroRotator, FVector(0.14f, 0.22f, 0.14f), true);

	// The real vehicle's one vectored thruster (MAVLink mode): a gimbal behind the hull that the
	// pan / tilt servos turn, a 18 cm motor pod pointing back from it and a two-blade propeller.
	ThrusterGimbal = CreateDefaultSubobject<USceneComponent>(TEXT("ThrusterGimbal"));
	ThrusterGimbal->SetupAttachment(Body);
	ThrusterGimbal->SetRelativeLocation(FVector(-74.f, 0.f, 0.f));
	VectorThruster = MakeMesh(TEXT("VectorThruster"), ThrusterGimbal, CylinderMesh,
		FVector(-9.f, 0.f, 0.f), FRotator(-90.f, 0.f, 0.f), FVector(0.12f, 0.12f, 0.18f), true);
	Propeller = MakeMesh(TEXT("Propeller"), ThrusterGimbal, CubeMesh,
		FVector(-19.f, 0.f, 0.f), FRotator::ZeroRotator, FVector(0.015f, 0.26f, 0.035f), false);

	MavDrive = CreateDefaultSubobject<UMavlinkDriveComponent>(TEXT("MavDrive"));

	// ---- perception camera + segmentation capture (identical transform) ----
	PerceptionCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("PerceptionCamera"));
	PerceptionCamera->SetupAttachment(Body);
	PerceptionCamera->SetRelativeLocation(FVector(72.f, 0.f, 8.f));
	PerceptionCamera->FieldOfView = 78.0f;
	PerceptionCamera->AspectRatio = 16.0f / 9.0f;
	PerceptionCamera->bConstrainAspectRatio = false;
	PerceptionCamera->bUsePawnControlRotation = false;
	ConfigureAUVPostProcess(PerceptionCamera->PostProcessSettings);
	PerceptionCamera->PostProcessBlendWeight = 1.0f;

	SegCapture = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("SegCapture"));
	SegCapture->SetupAttachment(PerceptionCamera);
	SegCapture->SetRelativeTransform(FTransform::Identity);
	SegCapture->FOVAngle = 78.0f;
	SegCapture->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
	SegCapture->bCaptureEveryFrame = false;
	SegCapture->bCaptureOnMovement = false;
	SegCapture->bAlwaysPersistRenderingState = true;
	SegCapture->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives;
	ConfigureAUVPostProcess(SegCapture->PostProcessSettings);
	SegCapture->PostProcessBlendWeight = 1.0f;

	// Also mirror the chase camera so the third-person view is not auto-exposed
	// differently from the perception view.


	// ---- chase camera -----------------------------------------------------
	ChaseArm = CreateDefaultSubobject<USpringArmComponent>(TEXT("ChaseArm"));
	ChaseArm->SetupAttachment(CollisionSphere);
	ChaseArm->TargetArmLength = 300.0f;
	ChaseArm->SocketOffset = FVector(0.f, 0.f, 60.f);
	ChaseArm->bDoCollisionTest = false;
	ChaseArm->bUsePawnControlRotation = false;
	ChaseArm->bInheritPitch = true;
	ChaseArm->bInheritYaw = true;
	ChaseArm->bInheritRoll = false;
	ChaseArm->bEnableCameraLag = true;
	ChaseArm->CameraLagSpeed = 6.0f;
	ChaseArm->bEnableCameraRotationLag = true;
	ChaseArm->CameraRotationLagSpeed = 8.0f;

	ChaseCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("ChaseCamera"));
	ChaseCamera->SetupAttachment(ChaseArm, USpringArmComponent::SocketName);
	ChaseCamera->FieldOfView = 90.0f;
	ChaseCamera->bUsePawnControlRotation = false;
	ConfigureAUVPostProcess(ChaseCamera->PostProcessSettings);
	ChaseCamera->PostProcessBlendWeight = 1.0f;

	// ---- headlight (off by default) ---------------------------------------
	Headlight = CreateDefaultSubobject<USpotLightComponent>(TEXT("Headlight"));
	Headlight->SetupAttachment(Body);
	Headlight->SetRelativeLocation(FVector(70.f, 0.f, -2.f));
	Headlight->SetRelativeRotation(FRotator(0.f, 0.f, 0.f));
	Headlight->SetIntensity(60000.0f);
	Headlight->SetAttenuationRadius(1500.0f);
	Headlight->SetInnerConeAngle(18.0f);
	Headlight->SetOuterConeAngle(42.0f);
	Headlight->SetLightColor(FLinearColor(0.85f, 0.95f, 1.0f));
	Headlight->SetCastShadows(false);
	Headlight->SetVisibility(false);

	// ---- live segmentation ------------------------------------------------
	LiveSeg = CreateDefaultSubobject<ULiveSegComponent>(TEXT("LiveSeg"));
	CheckpointVideo = CreateDefaultSubobject<UCheckpointVideoComponent>(TEXT("CheckpointVideo"));
}

UStaticMeshComponent* AAUVPawn::MakeMesh(const FName Name, USceneComponent* Parent, UStaticMesh* Mesh,
	const FVector& Location, const FRotator& Rotation, const FVector& Scale, bool bTrim)
{
	UStaticMeshComponent* Comp = CreateDefaultSubobject<UStaticMeshComponent>(Name);
	Comp->SetupAttachment(Parent);
	if (Mesh)
	{
		Comp->SetStaticMesh(Mesh);
	}
	Comp->SetRelativeLocation(Location);
	Comp->SetRelativeRotation(Rotation);
	Comp->SetRelativeScale3D(Scale);
	Comp->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Comp->SetCollisionProfileName(TEXT("NoCollision"));
	Comp->SetCastShadow(false);
	Comp->bReceivesDecals = false;
	// bTrim is consumed in BeginPlay when the dynamic material instances are built;
	// stash it in the component tag so the colouring pass knows which is which.
	if (bTrim)
	{
		Comp->ComponentTags.Add(TEXT("AUVTrim"));
	}
	return Comp;
}

void AAUVPawn::BeginPlay()
{
	Super::BeginPlay();

	// Apply editable tuning that the constructor could only default.
	if (CollisionSphere)
	{
		CollisionSphere->SetSphereRadius(FMath::Max(1.0f, CollisionRadius), false);
	}
	if (ChaseArm)
	{
		ChaseArm->TargetArmLength = ChaseArmLength;
	}
	ApplyCameraSettings();

	// Colour the primitives with dynamic material instances.
	//
	// The constructor's ConstructorHelpers finder for BasicShapeMaterial does not resolve in
	// this project (observed in PIE: every mesh's GetMaterial(0) came back as the engine
	// DefaultMaterial and the AUV rendered as a grey checkerboard), so load it here instead -
	// LoadObject at BeginPlay resolves it every time.
	if (BaseShapeMaterial == nullptr)
	{
		BaseShapeMaterial = LoadObject<UMaterialInterface>(
			nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	}

	DynamicMaterials.Reset();
	TArray<UStaticMeshComponent*> Meshes;
	GetComponents<UStaticMeshComponent>(Meshes);
	for (UStaticMeshComponent* Comp : Meshes)
	{
		if (Comp == nullptr)
		{
			continue;
		}
		// Prefer the known-good shape material; only fall back to whatever the mesh carries.
		UMaterialInterface* Base = BaseShapeMaterial;
		if (Base == nullptr)
		{
			Base = Comp->GetMaterial(0);
		}
		if (Base == nullptr)
		{
			continue;
		}
		UMaterialInstanceDynamic* MID = Comp->CreateDynamicMaterialInstance(0, Base);
		if (MID)
		{
			const bool bTrim = Comp->ComponentTags.Contains(TEXT("AUVTrim"));
			MID->SetVectorParameterValue(TEXT("Color"), bTrim ? TrimColor : HullColor);
			DynamicMaterials.Add(MID);
		}
	}

	if (Headlight)
	{
		Headlight->SetVisibility(bHeadlightOn);
	}
	if (ThrusterGimbal)
	{
		ThrusterGimbal->SetVisibility(false, /*bPropagateToChildren=*/true);
	}

	if (LiveSeg)
	{
		LiveSeg->SetCaptureSource(SegCapture, PerceptionCamera);
	}

	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		PC->SetViewTargetWithBlend(this, 0.0f);
		// AAUVPlayerController owns the input mode (its menus need the mouse)
		if (!PC->IsA<AAUVPlayerController>())
		{
			PC->bShowMouseCursor = false;
			FInputModeGameOnly InputMode;
			PC->SetInputMode(InputMode);
		}
	}

	// ---- unattended survey: -autosurvey [-autosurveylimit=SEC] [-autosurveyquit] [-autosurveydelay=SEC]
	//      [-autosurveymaxwait=SEC]. Not "-..._seconds=": the engine's own FParse::Value("seconds=")
	//      (benchmark mode) matches it as a substring and quits the game after that many seconds.
	//      -boardnav [-drop=random[:seed]|here]: the same wait and end, but the KV260 drives the
	//      route (board/docs/NAVIGATION.md); it wins over -autosurvey.
	const TCHAR* Cmd = FCommandLine::Get();
	// -mavnav: the KV260's MAVLink control process drives (wins over -boardnav and -autosurvey)
	if (FParse::Param(Cmd, TEXT("mavnav")))
	{
		FParse::Value(Cmd, TEXT("autosurveymaxwait="), AutoSurveyMaxWait);
		float Delay = 5.0f;
		FParse::Value(Cmd, TEXT("autosurveydelay="), Delay);
		ArmMavNav(Delay);
		bAutoSurveyQuit = FParse::Param(Cmd, TEXT("autosurveyquit"));
		return;
	}
	const bool bBoardNavCmd = FParse::Param(Cmd, TEXT("boardnav"));
	if (FParse::Param(Cmd, TEXT("autosurvey")) || bBoardNavCmd)
	{
		bBoardNav = bBoardNavCmd;
		FParse::Value(Cmd, TEXT("drop="), BoardNavDrop);
		bAutoSurveyPending = true;
		bAutoSurveyQuit = FParse::Param(Cmd, TEXT("autosurveyquit"));
		FParse::Value(Cmd, TEXT("autosurveylimit="), AutoSurveyMaxSeconds);
		FParse::Value(Cmd, TEXT("autosurveydelay="), AutoSurveyDelay);
		FParse::Value(Cmd, TEXT("autosurveymaxwait="), AutoSurveyMaxWait);
		AutoSurveyDelay = FMath::Max(0.0f, AutoSurveyDelay);
		UE_LOG(LogCoralAUV, Log,
			TEXT("AUVPawn: %s armed (waits for the splats and the detection server%s, then %.0f s; max %.0f s%s)"),
			bBoardNav ? TEXT("-boardnav") : TEXT("-autosurvey"),
			bBoardNav ? *FString::Printf(TEXT(" offering navigation; drop=%s"), *BoardNavDrop) : TEXT(""),
			AutoSurveyDelay, AutoSurveyMaxSeconds, bAutoSurveyQuit ? TEXT(", quit when done") : TEXT(""));
	}
}

FString AAUVPawn::BuildSurveyRoute(TArray<FVector>& OutWaypoints, bool& bOutFromFile)
{
	OutWaypoints.Reset();
	bOutFromFile = false;

	// ---- 1. route file (DEM-derived, terrain-following over the whole plot) ----
	if (!SurveyRouteFile.IsEmpty())
	{
		FString Path = SurveyRouteFile;
		if (FPaths::IsRelative(Path))
		{
			Path = FPaths::Combine(FPaths::ProjectDir(), TEXT(".."), TEXT(".."), SurveyRouteFile);
		}
		Path = FPaths::ConvertRelativePathToFull(Path);
		FString Text;
		if (FFileHelper::LoadFileToString(Text, *Path))
		{
			TSharedPtr<FJsonObject> Root;
			const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
			const TArray<TSharedPtr<FJsonValue>>* Wps = nullptr;
			if (FJsonSerializer::Deserialize(Reader, Root) && Root.IsValid()
				&& Root->TryGetArrayField(TEXT("waypoints"), Wps) && Wps != nullptr)
			{
				for (const TSharedPtr<FJsonValue>& V : *Wps)
				{
					const TArray<TSharedPtr<FJsonValue>>* P = nullptr;
					if (V.IsValid() && V->TryGetArray(P) && P != nullptr && P->Num() >= 3)
					{
						OutWaypoints.Add(FVector((*P)[0]->AsNumber(), (*P)[1]->AsNumber(), (*P)[2]->AsNumber()));
					}
				}
			}
			if (OutWaypoints.Num() >= 2)
			{
				bOutFromFile = true;
				return FString::Printf(TEXT("route file %s (%d waypoints)"), *Path, OutWaypoints.Num());
			}
			UE_LOG(LogCoralAUV, Warning, TEXT("AUVPawn: survey route file %s has no usable \"waypoints\" - generating instead"), *Path);
			OutWaypoints.Reset();
		}
		else
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("AUVPawn: survey route file %s not found - generating a lawnmower instead"), *Path);
		}
	}

	// ---- 2. generated lawnmower over SurveyArea*: legs along +/-X, stepped in +Y ----
	const double X0 = FMath::Min(SurveyAreaMin.X, SurveyAreaMax.X), X1 = FMath::Max(SurveyAreaMin.X, SurveyAreaMax.X);
	const double Y0 = FMath::Min(SurveyAreaMin.Y, SurveyAreaMax.Y), Y1 = FMath::Max(SurveyAreaMin.Y, SurveyAreaMax.Y);
	auto Axis = [](double A0, double A1, double Step)
	{
		// fixed step, the far edge appended if the step did not land on it (the last gap is
		// shorter, never longer), as scripts/healthmap/make_survey_path.py did
		TArray<double> V;
		Step = FMath::Max(Step, 1.0);
		for (double A = A0; A <= A1 + 1e-6; A += Step)
		{
			V.Add(A);
		}
		if (V.Num() == 0 || FMath::Abs(V.Last() - A1) > 1e-6)
		{
			V.Add(A1);
		}
		return V;
	};
	const TArray<double> Ys = Axis(Y0, Y1, SurveyLineSpacingCm);
	const TArray<double> Xs = Axis(X0, X1, SurveyStepCm);
	UWorld* W = GetWorld();
	int32 Traced = 0;
	for (int32 i = 0; i < Ys.Num(); ++i)
	{
		for (int32 k = 0; k < Xs.Num(); ++k)
		{
			const double X = (i % 2 == 0) ? Xs[k] : Xs[Xs.Num() - 1 - k];
			double Z = SurveyFallbackZ;
			if (W)
			{
				FHitResult Hit;
				FCollisionQueryParams Q(SCENE_QUERY_STAT(AUVSurveyRoute), false, this);
				if (W->LineTraceSingleByChannel(Hit, FVector(X, Ys[i], 2000.0), FVector(X, Ys[i], -3000.0), ECC_WorldStatic, Q))
				{
					Z = Hit.ImpactPoint.Z + AutopilotAltitudeCm;
					++Traced;
				}
			}
			OutWaypoints.Add(FVector(X, Ys[i], Z));
		}
	}
	return FString::Printf(TEXT("generated lawnmower X[%.0f, %.0f] Y[%.0f, %.0f] cm, %d legs x %d, spacing %.0f cm (%d/%d waypoints over collision)"),
		X0, X1, Y0, Y1, Ys.Num(), Xs.Num(), SurveyLineSpacingCm, Traced, OutWaypoints.Num());
}

bool AAUVPawn::StartSurvey(bool bTeleportToStart)
{
	TArray<FVector> Wps;
	bool bFromFile = false;
	const FString What = BuildSurveyRoute(Wps, bFromFile);
	if (Wps.Num() < 2)
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("AUVPawn: no survey route could be built (%s)"), *What);
		return false;
	}

	double Length = 0.0;
	for (int32 i = 1; i < Wps.Num(); ++i)
	{
		Length += FVector::Dist2D(Wps[i - 1], Wps[i]);
	}

	// Survey profile, as the 2026-09 health-map arms flew it (auv_93_survey_route.py).
	AutopilotArriveRadius = 70.0f;
	AutopilotSlowRadius = 75.0f;
	AutopilotTurnSpeed = 2.0f;
	bAutopilotLoop = false;
	bAutopilotSurveyPitch = true;
	// A route file already terrain-follows the DEM; the trace-based hold only works over the
	// centre-tile proxy collision and would fight it. A generated route needs the hold.
	bAutopilotHoldAltitude = !bFromFile;
	SetAutopilotPath(Wps, TArray<FVector>(), SurveySpeed);

	int32 StartIndex = 0;
	if (bTeleportToStart)
	{
		const float Yaw = static_cast<float>((Wps[1] - Wps[0]).Rotation().Yaw);
		SetActorLocationAndRotation(Wps[0], FRotator(AutopilotSurveyPitchDegrees, Yaw, 0.0f), false, nullptr, ETeleportType::TeleportPhysics);
		CurrentVelocity = FVector::ZeroVector;
	}
	else
	{
		double Best = TNumericLimits<double>::Max();
		for (int32 i = 0; i < Wps.Num(); ++i)
		{
			const double D = FVector::DistSquared(Wps[i], GetActorLocation());
			if (D < Best)
			{
				Best = D;
				StartIndex = i;
			}
		}
	}

	if (!bPerceptionView)
	{
		ToggleCameraView();
	}
	if (LiveSeg)
	{
		LiveSeg->bMapEnabled = true;
		if (bTeleportToStart)
		{
			LiveSeg->ResetMap();      // a fresh map for a fresh survey
		}
	}

	StartAutopilot();
	AutopilotIndex = StartIndex;
	bRouteIsSurvey = true;
	if (CheckpointVideo)
	{
		CheckpointVideo->PlanSurvey(StartIndex, 0.0f);   // AutoSurvey re-plans with its time limit
	}
	UE_LOG(LogCoralAUV, Log,
		TEXT("AUVPawn: SURVEY started - %s, %.1f m, %.0f cm/s (~%.0f s), pitch %.0f, hold-altitude %s, from waypoint %d%s"),
		*What, Length / 100.0, AutopilotSpeed, Length / FMath::Max(AutopilotSpeed, 1.0f), AutopilotSurveyPitchDegrees,
		bAutopilotHoldAltitude ? TEXT("on") : TEXT("off (route Z)"), StartIndex,
		bTeleportToStart ? TEXT(" (teleported, map reset)") : TEXT(""));
	return true;
}

void AAUVPawn::AutoSurvey()
{
	StopMavNav();
	if (bBoardNav && LiveSeg)
	{
		LiveSeg->bBoardNavDrive = false;   // the console's AutoSurvey replaces a board-driven run
	}
	bBoardNav = false;
	bAutoSurveyPending = false;
	AutoSurveyEndGrace = 0.0f;
	bAutoSurveyActive = StartSurvey(true);
	if (bAutoSurveyActive && CheckpointVideo)
	{
		CheckpointVideo->PlanSurvey(AutopilotIndex, AutoSurveyMaxSeconds);
	}
}

void AAUVPawn::ArmAutoSurvey(float DelaySeconds)
{
	StopMavNav();
	if (bBoardNav && LiveSeg)
	{
		LiveSeg->bBoardNavDrive = false;
	}
	bBoardNav = false;
	bAutoSurveyPending = true;
	bAutoSurveyActive = false;
	bAutoSurveyQuit = false;
	AutoSurveyWait = 0.0f;
	AutoSurveyReadyAt = -1.0f;
	AutoSurveyEndGrace = 0.0f;
	AutoSurveyDelay = FMath::Max(0.0f, DelaySeconds);
	FParse::Value(FCommandLine::Get(), TEXT("autosurveylimit="), AutoSurveyMaxSeconds);
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: auto survey armed from the menu (waits for the splats and the detection server, then %.0f s; max %.0f s)"),
		AutoSurveyDelay, AutoSurveyMaxSeconds);
}

void AAUVPawn::CancelAutoSurvey()
{
	bAutoSurveyPending = false;
	bAutoSurveyActive = false;
	AutoSurveyEndGrace = 0.0f;
	if (bMavNav && MavDrive && MavDrive->IsOpen())
	{
		MavDrive->SendArm(false);                  // the operator's stop
	}
	StopMavNav();
	if (bBoardNav)
	{
		StopAutopilot();
		if (LiveSeg)
		{
			LiveSeg->bBoardNavDrive = false;
		}
		bBoardNav = false;
	}
	if (CheckpointVideo)
	{
		CheckpointVideo->Cancel();
	}
}

void AAUVPawn::BoardNav()
{
	ArmBoardNav(0.0f);
}

void AAUVPawn::ArmBoardNav(float DelaySeconds)
{
	if (bAutoSurveyActive)
	{
		CancelAutoSurvey();               // a survey already flying: replace it
	}
	StopMavNav();
	bBoardNav = true;
	bAutoSurveyPending = true;
	bAutoSurveyActive = false;
	bAutoSurveyQuit = false;
	AutoSurveyWait = 0.0f;
	AutoSurveyReadyAt = -1.0f;
	AutoSurveyEndGrace = 0.0f;
	AutoSurveyDelay = FMath::Max(0.0f, DelaySeconds);
	FParse::Value(FCommandLine::Get(), TEXT("autosurveylimit="), AutoSurveyMaxSeconds);
	FParse::Value(FCommandLine::Get(), TEXT("drop="), BoardNavDrop);
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: board-driven survey armed (waits for the splats and a server offering navigation, then %.0f s; max %.0f s; drop=%s)"),
		AutoSurveyDelay, AutoSurveyMaxSeconds, *BoardNavDrop);
}

FString AAUVPawn::BoardNavStatusText() const
{
	if (IsMavNavMode() && MavDrive)
	{
		if (bAutoSurveyPending)
		{
			return FString::Printf(TEXT("MAVLINK NAV  waiting for the reef and the board  (%s)"),
				MavDrive->IsBoardAlive() ? *FString::Printf(TEXT("board %s"), RWBoardFsm::Name(MavDrive->BoardState))
				: *FString::Printf(TEXT("no answer from %s"), *MavDrive->PeerText()));
		}
		return MavDrive->StatusLine()
			+ (MavFailsafes > 0 ? FString::Printf(TEXT("  |  %d failsafe%s"), MavFailsafes, MavFailsafes == 1 ? TEXT("") : TEXT("s")) : FString())
			+ (bMavNavEnding ? TEXT("  (survey over)") : TEXT(""));
	}
	if (!IsBoardNavMode())
	{
		return FString();
	}
	if (bAutoSurveyPending)
	{
		return FString::Printf(TEXT("BOARD NAV  waiting for the reef and the board (%s)"),
			(LiveSeg && LiveSeg->bServerCanNav) ? TEXT("board offers navigation")
			: (LiveSeg && LiveSeg->bOnline) ? TEXT("server does NOT offer navigation - run the board with --reply")
			: TEXT("server offline"));
	}
	if (BoardNavFlownSeq == 0)
	{
		return BoardNavSinceStart >= 10.0f ? FString(TEXT("BOARD NAV  waiting for board navigation"))
			: FString(TEXT("BOARD NAV  starting"));
	}
	return FString::Printf(TEXT("BOARD NAV  %s  %d/%d  seq %d%s"), *BoardNavState, BoardNavPatchesDone,
		BoardNavPatchesTotal, BoardNavFlownSeq, bBoardNavEnding ? TEXT("  (survey over)") : TEXT(""));
}

void AAUVPawn::PlaceBoardNavDrop()
{
	FString Mode = BoardNavDrop.TrimStartAndEnd();
	if (Mode.StartsWith(TEXT("here"), ESearchCase::IgnoreCase))
	{
		UE_LOG(LogCoralAUV, Log, TEXT("BOARD NAV: no drop (-drop=here), starting at (%.0f, %.0f, %.0f)"),
			GetActorLocation().X, GetActorLocation().Y, GetActorLocation().Z);
		return;
	}
	if (!Mode.StartsWith(TEXT("random"), ESearchCase::IgnoreCase))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("BOARD NAV: unknown -drop=%s, using random"), *Mode);
	}
	// random[:seed] - a fixed seed gives a reproducible drop point
	FRandomStream Rng;
	FString SeedText;
	if (Mode.Split(TEXT(":"), nullptr, &SeedText) && SeedText.IsNumeric())
	{
		Rng.Initialize(FCString::Atoi(*SeedText));
	}
	else
	{
		Rng.GenerateNewSeed();
	}
	const double X0 = FMath::Min(SurveyAreaMin.X, SurveyAreaMax.X), X1 = FMath::Max(SurveyAreaMin.X, SurveyAreaMax.X);
	const double Y0 = FMath::Min(SurveyAreaMin.Y, SurveyAreaMax.Y), Y1 = FMath::Max(SurveyAreaMin.Y, SurveyAreaMax.Y);
	const double X = Rng.FRandRange(X0, X1);
	const double Y = Rng.FRandRange(Y0, Y1);
	const float Yaw = static_cast<float>(Rng.FRandRange(-180.0, 180.0));
	// 3 m over the reef where the proxy collision is (centre tiles), else ~3.2 m over the mean reef.
	// The trace skips volumes: the underwater post-process volume's top face (the sea surface,
	// z = 0) blocks WorldStatic, and a drop "3 m over" it left the AUV above the water, unable to
	// sweep back in (found by the first MAVLink run: stuck at z = 35, the sphere radius).
	double Z = SurveyFallbackZ + 200.0;
	bool bTraced = false;
	FString Skipped;
	if (UWorld* W = GetWorld())
	{
		FCollisionQueryParams Q(SCENE_QUERY_STAT(AUVBoardNavDrop), false, this);
		for (int32 Try = 0; Try < 8; ++Try)
		{
			FHitResult Hit;
			if (!W->LineTraceSingleByChannel(Hit, FVector(X, Y, 2000.0), FVector(X, Y, -3000.0), ECC_WorldStatic, Q))
			{
				break;
			}
			AActor* A = Hit.GetActor();
			if (A != nullptr && A->IsA<AVolume>())
			{
				Skipped += FString::Printf(TEXT(" %s@%.0f"), *A->GetName(), Hit.ImpactPoint.Z);
				Q.AddIgnoredActor(A);
				continue;
			}
			Z = Hit.ImpactPoint.Z + 300.0;
			bTraced = true;
			Skipped += FString::Printf(TEXT(" [hit %s / %s at z %.0f]"), A ? *A->GetName() : TEXT("?"),
				Hit.GetComponent() ? *Hit.GetComponent()->GetName() : TEXT("?"), Hit.ImpactPoint.Z);
			break;
		}
	}
	if (Z > DropMaxZ)
	{
		Skipped += FString::Printf(TEXT(" (clamped from %.0f to DropMaxZ %.0f)"), Z, DropMaxZ);
		Z = DropMaxZ;
	}
	SetActorLocationAndRotation(FVector(X, Y, Z), FRotator(AutopilotSurveyPitchDegrees, Yaw, 0.0f), false, nullptr,
		ETeleportType::TeleportPhysics);
	CurrentVelocity = FVector::ZeroVector;
	UE_LOG(LogCoralAUV, Log, TEXT("BOARD NAV: dropped at (%.0f, %.0f, %.0f) yaw %.0f (seed %d, z from %s)%s%s"),
		X, Y, Z, Yaw, Rng.GetInitialSeed(), bTraced ? TEXT("a trace + 300 cm") : TEXT("SurveyFallbackZ + 200 cm"),
		Skipped.IsEmpty() ? TEXT("") : TEXT(","), *Skipped);
}

bool AAUVPawn::StartBoardNav()
{
	bAutoSurveyPending = false;
	AutoSurveyEndGrace = 0.0f;
	if (LiveSeg == nullptr || LiveSeg->bSendOnly || !LiveSeg->bServerCanNav)
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("BOARD NAV: cannot start - %s"),
			LiveSeg == nullptr ? TEXT("no LiveSeg component")
			: LiveSeg->bSendOnly ? TEXT("send-only mode (the board cannot steer without replies; drop -sendonly)")
			: TEXT("the server never offered navigation (SERVER_INFO \"nav\"; run the board with --reply and a DEM)"));
		bBoardNav = false;
		return false;
	}

	// automatic video checkpoints are off: their placement needs the whole route's length up front
	if (CheckpointVideo)
	{
		CheckpointVideo->Cancel();
	}

	// The survey profile StartSurvey flies, with the altitude hold OFF: the board's z values
	// already follow the DEM (1.2 m above the reef), like the route file.
	AutopilotArriveRadius = 70.0f;
	AutopilotSlowRadius = 75.0f;
	AutopilotTurnSpeed = 2.0f;
	bAutopilotLoop = false;
	bAutopilotSurveyPitch = true;
	bAutopilotHoldAltitude = false;
	StopAutopilot();
	AutopilotWaypoints.Reset();
	AutopilotLookAt.Reset();
	bRouteIsSurvey = false;

	PlaceBoardNavDrop();
	if (!bPerceptionView)
	{
		ToggleCameraView();
	}

	// A command still on the latest response belongs to the previous mission (a RESET_MAP ends
	// it on the board): ignore it and anything older; the new mission's seqs are higher.
	const FBoardNavCommand& Old = LiveSeg->GetLatestNavCommand();
	BoardNavIgnoreSeq = Old.bValid ? Old.Seq : 0;
	BoardNavIgnoreMission = Old.bValid ? Old.Mission : 0;
	BoardNavServerSerial = LiveSeg->GetServerInfoSerial();

	LiveSeg->bMapEnabled = true;
	LiveSeg->SetNavDoneSeq(0);
	LiveSeg->bBoardNavDrive = true;
	LiveSeg->ResetMap();                      // a fresh map, and the board starts a new mission

	BoardNavFlownSeq = 0;
	BoardNavElapsed = 0.0f;
	BoardNavSinceStart = 0.0f;
	bBoardNavEnding = false;
	bBoardNavWaitLogged = false;
	BoardNavState.Reset();
	BoardNavPatchesDone = 0;
	BoardNavPatchesTotal = 0;
	bAutoSurveyActive = true;
	UE_LOG(LogCoralAUV, Log, TEXT("BOARD NAV: survey started - NAV_DRIVE on, RESET_MAP sent, waiting for the board's first command%s"),
		BoardNavIgnoreSeq > 0 ? *FString::Printf(TEXT(" (ignoring mission %d up to seq %d)"), BoardNavIgnoreMission, BoardNavIgnoreSeq) : TEXT(""));
	return true;
}

void AAUVPawn::EndBoardNav(const TCHAR* Why)
{
	if (bBoardNavEnding)
	{
		return;
	}
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: SURVEY ended after %.1f s (board nav: %s, seq %d, patches %d/%d)"),
		BoardNavElapsed, Why, BoardNavFlownSeq, BoardNavPatchesDone, BoardNavPatchesTotal);
	StopAutopilot();
	bBoardNavEnding = true;
	AutoSurveyEndGrace = 0.0f;
}

void AAUVPawn::TickBoardNav(float Dt)
{
	if (bBoardNavEnding)
	{
		// a few seconds of hover so the last frames reach the board before the socket closes
		AutoSurveyEndGrace += Dt;
		if (AutoSurveyEndGrace >= 3.0f)
		{
			bAutoSurveyActive = false;
			bBoardNavEnding = false;
			if (LiveSeg)
			{
				LiveSeg->bBoardNavDrive = false;
			}
			bBoardNav = false;
			if (bAutoSurveyQuit)
			{
				RequestQuit(TEXT("-autosurveyquit"));
			}
		}
		return;
	}
	if (LiveSeg == nullptr)
	{
		EndBoardNav(TEXT("no LiveSeg component"));
		return;
	}

	BoardNavSinceStart += Dt;
	if (!(CheckpointVideo && CheckpointVideo->IsHolding()))
	{
		BoardNavElapsed += Dt;               // a checkpoint pause does not count, as in -autosurvey
	}

	// a new connection (board program restarted / display switched): its seqs start over
	if (LiveSeg->GetServerInfoSerial() != BoardNavServerSerial)
	{
		BoardNavServerSerial = LiveSeg->GetServerInfoSerial();
		BoardNavIgnoreSeq = 0;
		BoardNavIgnoreMission = 0;
	}

	const FBoardNavCommand& C = LiveSeg->GetLatestNavCommand();
	const bool bStale = !C.bValid || (BoardNavIgnoreSeq > 0 && C.Mission == BoardNavIgnoreMission && C.Seq <= BoardNavIgnoreSeq);
	if (!bStale)
	{
		BoardNavState = C.State;
		BoardNavPatchesDone = C.PatchesDone;
		BoardNavPatchesTotal = C.PatchesTotal;
		if (C.Seq != BoardNavFlownSeq)
		{
			BoardNavFlownSeq = C.Seq;
			if (C.bEnd)
			{
				EndBoardNav(TEXT("the board says DONE"));
				return;
			}
			if (C.Waypoints.Num() > 0)
			{
				SetAutopilotPath(C.Waypoints, TArray<FVector>(), C.SpeedCms);
				StartAutopilot();
				UE_LOG(LogCoralAUV, Log, TEXT("BOARD NAV: seq %d %s - %d waypoints at %.0f cm/s, patch %d, %d/%d patches done"),
					C.Seq, *C.State, C.Waypoints.Num(), AutopilotSpeed, C.PatchIndex, C.PatchesDone, C.PatchesTotal);
			}
			else
			{
				// nothing to fly: finished as soon as it arrived
				UE_LOG(LogCoralAUV, Warning, TEXT("BOARD NAV: seq %d %s has no waypoints - acknowledged at once"), C.Seq, *C.State);
				LiveSeg->SetNavDoneSeq(C.Seq);
			}
		}
		else if (bAutopilotFinished && LiveSeg->GetNavDoneSeq() != C.Seq)
		{
			// last waypoint reached: NAV_DONE rides on every request from now on
			LiveSeg->SetNavDoneSeq(C.Seq);
			UE_LOG(LogCoralAUV, Log, TEXT("BOARD NAV: seq %d %s finished after %.1f s"), C.Seq, *C.State, AutopilotElapsed);
		}
	}

	if (BoardNavFlownSeq == 0 && BoardNavSinceStart >= 10.0f && !bBoardNavWaitLogged)
	{
		bBoardNavWaitLogged = true;
		UE_LOG(LogCoralAUV, Warning, TEXT("BOARD NAV: no command from the board after 10 s - waiting for board navigation (holding)"));
	}

	if (AutoSurveyMaxSeconds > 0.0f && BoardNavElapsed >= AutoSurveyMaxSeconds)
	{
		EndBoardNav(TEXT("-autosurveylimit reached"));
	}
}

//~ MAVLink-driven survey ---------------------------------------------------------------------

void AAUVPawn::MavNav()
{
	ArmMavNav(0.0f);
}

void AAUVPawn::ArmMavNav(float DelaySeconds)
{
	if (bAutoSurveyActive)
	{
		CancelAutoSurvey();                       // a survey already flying: replace it
	}
	if (bBoardNav && LiveSeg)
	{
		LiveSeg->bBoardNavDrive = false;
	}
	bBoardNav = false;
	bMavNav = true;
	bMavNavEnding = false;
	bAutoSurveyPending = true;
	bAutoSurveyActive = false;
	AutoSurveyWait = 0.0f;
	AutoSurveyReadyAt = -1.0f;
	AutoSurveyEndGrace = 0.0f;
	AutoSurveyDelay = FMath::Max(0.0f, DelaySeconds);
	FParse::Value(FCommandLine::Get(), TEXT("autosurveylimit="), AutoSurveyMaxSeconds);
	FParse::Value(FCommandLine::Get(), TEXT("drop="), BoardNavDrop);
	// open the link now: the board only answers a vehicle it hears from, and the wait needs its heartbeat
	if (MavDrive && !MavDrive->IsOpen())
	{
		MavDrive->Open();
	}
	if (ThrusterGimbal)
	{
		ThrusterGimbal->SetVisibility(true, true);
	}
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: MAVLink-driven survey armed (waits for the splats and the board at %s, then %.0f s; max %.0f s; drop=%s)"),
		MavDrive ? *MavDrive->PeerText() : TEXT("?"), AutoSurveyDelay, AutoSurveyMaxSeconds, *BoardNavDrop);
}

bool AAUVPawn::StartMavNav()
{
	bAutoSurveyPending = false;
	AutoSurveyEndGrace = 0.0f;
	if (MavDrive == nullptr || !MavDrive->IsOpen())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("MAVLINK NAV: cannot start - the link is not open (see the MAVLink lines above)"));
		bMavNav = false;
		return false;
	}
	if (CheckpointVideo)
	{
		CheckpointVideo->Cancel();
	}
	StopAutopilot();
	AutopilotWaypoints.Reset();
	AutopilotLookAt.Reset();
	bRouteIsSurvey = false;

	PlaceBoardNavDrop();
	// The vehicle flies level; the camera looks down from a fixed mount at the survey pitch
	// (the kinematic autopilot pitched the whole hull instead).
	SetActorRotation(FRotator(0.0f, GetActorRotation().Yaw, 0.0f));
	if (PerceptionCamera)
	{
		PerceptionCamera->SetRelativeRotation(FRotator(AutopilotSurveyPitchDegrees, 0.0f, 0.0f));
	}
	CurrentVelocity = FVector::ZeroVector;
	MavDrive->YawRateDegS = MavDrive->PitchRateDegS = 0.0f;
	if (!bPerceptionView)
	{
		ToggleCameraView();
	}
	if (LiveSeg)
	{
		LiveSeg->bMapEnabled = true;
		LiveSeg->ResetMap();                      // a fresh health map for a fresh survey
	}

	bMavNavEnding = false;
	bMavSawDisarmed = false;
	bMavSawActive = false;
	bMavWaitLogged = false;
	MavPrevState = MavDrive->BoardState;
	MavFailsafes = 0;
	MavCommandTimer = 0.0f;
	MavElapsed = 0.0f;
	MavSinceStart = 0.0f;
	bAutoSurveyActive = true;
	UE_LOG(LogCoralAUV, Log, TEXT("MAVLINK NAV: survey started - %s mode, board %s; disarm (new mission), arm, start"),
		MavDrive->DriveMode == EMavDriveMode::Physics ? TEXT("physics") : TEXT("cheat"), RWBoardFsm::Name(MavDrive->BoardState));
	return true;
}

void AAUVPawn::EndMavNav(const TCHAR* Why)
{
	if (bMavNavEnding)
	{
		return;
	}
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: SURVEY ended after %.1f s (MAVLink nav: %s, patches %d/%d, %d failsafe(s), rx %u tx %u bad %u)"),
		MavElapsed, Why, MavDrive ? MavDrive->BoardPatchesDone : 0, MavDrive ? MavDrive->BoardPatchesTotal : 0, MavFailsafes,
		MavDrive ? MavDrive->RxPackets : 0, MavDrive ? MavDrive->TxPackets : 0, MavDrive ? MavDrive->RxBadCrc : 0);
	if (MavDrive)
	{
		MavDrive->SendArm(false);                 // leave the board disarmed (neutral outputs)
	}
	bMavNavEnding = true;
	AutoSurveyEndGrace = 0.0f;
}

void AAUVPawn::StopMavNav()
{
	if (!bMavNav)
	{
		return;
	}
	bMavNav = false;
	bMavNavEnding = false;
	if (PerceptionCamera)
	{
		PerceptionCamera->SetRelativeRotation(FRotator::ZeroRotator);
	}
}

void AAUVPawn::TickMavNav(float Dt)
{
	if (bMavNavEnding)
	{
		// a few seconds of hover so the last frames reach the vision board before anything closes
		AutoSurveyEndGrace += Dt;
		if (AutoSurveyEndGrace >= 3.0f)
		{
			bAutoSurveyActive = false;
			const bool bQuit = bAutoSurveyQuit;
			StopMavNav();
			if (bQuit)
			{
				RequestQuit(TEXT("-autosurveyquit"));
			}
		}
		return;
	}
	if (MavDrive == nullptr || !MavDrive->IsOpen())
	{
		EndMavNav(TEXT("the link closed"));
		return;
	}
	MavSinceStart += Dt;
	MavElapsed += Dt;
	MavCommandTimer -= Dt;

	if (!MavDrive->IsBoardAlive())
	{
		if (MavSinceStart >= 5.0f && !bMavWaitLogged)
		{
			bMavWaitLogged = true;
			UE_LOG(LogCoralAUV, Warning, TEXT("MAVLINK NAV: no heartbeat from the board at %s - holding (is reefwatch_control running?)"),
				*MavDrive->PeerText());
		}
		return;
	}
	bMavWaitLogged = false;

	const int32 S = MavDrive->BoardState;
	if (S != MavPrevState)
	{
		if (S == RWBoardFsm::Failsafe && bMavSawDisarmed)
		{
			++MavFailsafes;
			UE_LOG(LogCoralAUV, Warning, TEXT("MAVLINK NAV: the board went to FAILSAFE (it lost our state for 0.2 s - a frame hitch?); re-arming to resume"));
		}
		MavPrevState = S;
	}

	// 1. a fresh mission: disarm first (the board then forgets any earlier, unfinished one)
	if (!bMavSawDisarmed)
	{
		if (S == RWBoardFsm::Disarmed)
		{
			bMavSawDisarmed = true;
			MavCommandTimer = 0.0f;
		}
		else if (MavCommandTimer <= 0.0f)
		{
			MavDrive->SendArm(false);
			MavCommandTimer = 0.5f;
		}
		return;
	}

	if (RWBoardFsm::IsMoving(S))
	{
		bMavSawActive = true;
	}
	if (S == RWBoardFsm::Done && bMavSawActive)
	{
		EndMavNav(TEXT("the board says DONE"));
		return;
	}

	// 2. arm (also after a FAILSAFE: the board resumes the same mission), 3. start
	if (MavCommandTimer <= 0.0f)
	{
		if (S == RWBoardFsm::Disarmed || S == RWBoardFsm::Failsafe)
		{
			MavDrive->SendArm(true);
			MavCommandTimer = 1.0f;
		}
		else if (S == RWBoardFsm::Idle || S == RWBoardFsm::Done)
		{
			MavDrive->SendMissionStart();
			MavCommandTimer = 1.0f;
		}
	}

	if (AutoSurveyMaxSeconds > 0.0f && MavElapsed >= AutoSurveyMaxSeconds)
	{
		EndMavNav(TEXT("-autosurveylimit reached"));
	}
}

void AAUVPawn::UpdateThrusterVisual(float Dt)
{
	if (MavDrive == nullptr || ThrusterGimbal == nullptr || !ThrusterGimbal->IsVisible())
	{
		return;
	}
	// the force direction is (pitch -tilt, yaw -pan) in the body: see UMavlinkDriveComponent::StepPhysics
	ThrusterGimbal->SetRelativeRotation(FRotator(-MavDrive->TiltDeg, -MavDrive->PanDeg, 0.0f));
	if (Propeller)
	{
		PropellerRoll = FMath::Fmod(PropellerRoll + MavDrive->Throttle * 1440.0f * Dt, 360.0f);   // a readable spin, not the real 12k rpm
		Propeller->SetRelativeRotation(FRotator(0.0f, 0.0f, PropellerRoll));
	}
}

void AAUVPawn::RequestQuit(const TCHAR* Why)
{
	if (bQuitRequested)
	{
		return;
	}
	bQuitRequested = true;
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: quitting (%s)"), Why);
	UKismetSystemLibrary::QuitGame(this, Cast<APlayerController>(GetController()), EQuitPreference::Quit, false);
}

void AAUVPawn::TickAutoSurvey(float Dt)
{
	if (bAutoSurveyPending)
	{
		AutoSurveyWait += Dt;
		// Ready = every splat tile resident and the detection server answering. Give up waiting
		// for either after AutoSurveyMaxWait s and fly anyway (the log says which was missing).
		int32 Total = 0, Loaded = 0;
		for (TActorIterator<ALCCActorBase> It(GetWorld()); It; ++It)
		{
			++Total;
			if (ULCCComponentBase* Comp = It->GetLCCComponent())
			{
				Loaded += Comp->CheckIfLoaded() ? 1 : 0;
			}
		}
		const bool bSplats = (Total == 0 || Loaded == Total);
		// MAVLink-driven: the vision server is not needed to fly, the board's control process is
		const bool bOnline = bMavNav || (LiveSeg == nullptr || !LiveSeg->bSegEnabled || LiveSeg->bOnline);
		// board-driven: the server must also have said it can drive (SERVER_INFO "nav": true)
		const bool bNav = bMavNav ? (MavDrive != nullptr && MavDrive->IsBoardAlive())
			: (!bBoardNav || (LiveSeg != nullptr && LiveSeg->bServerCanNav));
		const bool bTimeout = AutoSurveyWait > AutoSurveyMaxWait;
		if ((bSplats && bOnline && bNav) || bTimeout)
		{
			if (AutoSurveyReadyAt < 0.0f)
			{
				AutoSurveyReadyAt = AutoSurveyWait;
				UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: %s ready after %.1f s (splats %d/%d, server %s%s)%s"),
					bMavNav ? TEXT("-mavnav") : bBoardNav ? TEXT("-boardnav") : TEXT("-autosurvey"),
					AutoSurveyWait, Loaded, Total,
					bMavNav ? ((LiveSeg && LiveSeg->bOnline) ? TEXT("online") : TEXT("offline, not needed")) : bOnline ? TEXT("online") : TEXT("OFFLINE"),
					bMavNav ? (bNav ? TEXT(", MAVLink board answering") : TEXT(", NO MAVLink board"))
					: bBoardNav ? (bNav ? TEXT(", offers navigation") : TEXT(", NO navigation")) : TEXT(""),
					bTimeout ? TEXT(" - timed out waiting") : TEXT(""));
			}
			if (AutoSurveyWait - AutoSurveyReadyAt >= AutoSurveyDelay)
			{
				if (bMavNav)
				{
					if (!StartMavNav() && bAutoSurveyQuit)
					{
						RequestQuit(TEXT("-mavnav: the MAVLink link could not be opened"));
					}
				}
				else if (bBoardNav)
				{
					// never fly a board-driven survey against a server that cannot drive
					if (!StartBoardNav() && bAutoSurveyQuit)
					{
						RequestQuit(TEXT("-boardnav: the server offers no navigation"));
					}
				}
				else
				{
					AutoSurvey();
					if (!bAutoSurveyActive && bAutoSurveyQuit)
					{
						RequestQuit(TEXT("-autosurvey: no route"));
					}
				}
			}
		}
		return;
	}

	if (!bAutoSurveyActive)
	{
		return;
	}

	if (bMavNav)
	{
		TickMavNav(Dt);
		return;
	}
	if (bBoardNav)
	{
		TickBoardNav(Dt);
		return;
	}

	const bool bTimeUp = AutoSurveyMaxSeconds > 0.0f && AutopilotElapsed >= AutoSurveyMaxSeconds;
	if (bAutopilot && !bAutopilotFinished && !bTimeUp)
	{
		return;
	}
	if (AutoSurveyEndGrace == 0.0f)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: SURVEY ended after %.1f s (%s, waypoint %d/%d)"),
			AutopilotElapsed, bAutopilotFinished ? TEXT("route complete") : (bTimeUp ? TEXT("-autosurveylimit reached") : TEXT("stopped")),
			AutopilotIndex + 1, AutopilotWaypoints.Num());
		StopAutopilot();
	}
	// a few seconds of hover so the last frames reach the server before the socket closes
	AutoSurveyEndGrace += Dt;
	if (AutoSurveyEndGrace >= 3.0f)
	{
		bAutoSurveyActive = false;
		if (bAutoSurveyQuit)
		{
			RequestQuit(TEXT("-autosurveyquit"));
		}
	}
}

void AAUVPawn::ApplyCameraSettings()
{
	if (PerceptionCamera)
	{
		PerceptionCamera->FieldOfView = PerceptionFOV;
		PerceptionCamera->AspectRatio = 16.0f / 9.0f;
		PerceptionCamera->bConstrainAspectRatio = bConstrainPerceptionAspect;
	}
	if (SegCapture)
	{
		SegCapture->FOVAngle = PerceptionFOV;
	}
}

void AAUVPawn::SetupPlayerInputComponent(UInputComponent* PlayerInputComponent)
{
	Super::SetupPlayerInputComponent(PlayerInputComponent);

	if (PlayerInputComponent == nullptr)
	{
		return;
	}

	PlayerInputComponent->BindAxis(TEXT("AUV_MoveForward"), this, &AAUVPawn::OnMoveForward);
	PlayerInputComponent->BindAxis(TEXT("AUV_MoveRight"), this, &AAUVPawn::OnMoveRight);
	PlayerInputComponent->BindAxis(TEXT("AUV_MoveUp"), this, &AAUVPawn::OnMoveUp);
	PlayerInputComponent->BindAxis(TEXT("AUV_Turn"), this, &AAUVPawn::OnTurn);
	PlayerInputComponent->BindAxis(TEXT("AUV_LookUp"), this, &AAUVPawn::OnLookUp);

	PlayerInputComponent->BindAction(TEXT("AUV_ToggleCamera"), IE_Pressed, this, &AAUVPawn::ToggleCameraView);
	PlayerInputComponent->BindAction(TEXT("AUV_CycleHUD"), IE_Pressed, this, &AAUVPawn::CycleHudMode);
	PlayerInputComponent->BindAction(TEXT("AUV_ToggleHeadlight"), IE_Pressed, this, &AAUVPawn::ToggleHeadlight);
	PlayerInputComponent->BindAction(TEXT("AUV_ToggleAutopilot"), IE_Pressed, this, &AAUVPawn::ToggleAutopilot);
	PlayerInputComponent->BindAction(TEXT("AUV_ToggleMinimap"), IE_Pressed, this, &AAUVPawn::ToggleMinimap);
	PlayerInputComponent->BindAction(TEXT("AUV_ResetMap"), IE_Pressed, this, &AAUVPawn::ResetHealthMap);
	PlayerInputComponent->BindAction(TEXT("AUV_ToggleOverlay"), IE_Pressed, this, &AAUVPawn::ToggleWorldOverlay);
	PlayerInputComponent->BindAction(TEXT("AUV_HealthMapView"), IE_Pressed, this, &AAUVPawn::ToggleHealthMapView);
	PlayerInputComponent->BindAction(TEXT("AUV_Checkpoint"), IE_Pressed, this, &AAUVPawn::TriggerCheckpointVideo);
	PlayerInputComponent->BindAction(TEXT("AUV_Boost"), IE_Pressed, this, &AAUVPawn::OnBoostPressed);
	PlayerInputComponent->BindAction(TEXT("AUV_Boost"), IE_Released, this, &AAUVPawn::OnBoostReleased);
	PlayerInputComponent->BindAction(TEXT("AUV_Slow"), IE_Pressed, this, &AAUVPawn::OnSlowPressed);
	PlayerInputComponent->BindAction(TEXT("AUV_Slow"), IE_Released, this, &AAUVPawn::OnSlowReleased);
}

void AAUVPawn::OnMoveForward(float Value) { InputForward = Value; }
void AAUVPawn::OnMoveRight(float Value) { InputRight = Value; }
void AAUVPawn::OnMoveUp(float Value) { InputUp = Value; }
void AAUVPawn::OnTurn(float Value) { InputTurn = Value; }
// Pitch sense. The ini mapping is MouseY x -1; with that alone, mouse-up pitched the nose
// DOWN (reported from PIE). Negate again for the non-inverted default.
void AAUVPawn::OnLookUp(float Value) { InputLookUp = bInvertPitch ? Value : -Value; }
void AAUVPawn::OnBoostPressed() { bBoost = true; }
void AAUVPawn::OnBoostReleased() { bBoost = false; }
void AAUVPawn::OnSlowPressed() { bSlow = true; }
void AAUVPawn::OnSlowReleased() { bSlow = false; }

void AAUVPawn::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	const float Dt = FMath::Clamp(DeltaSeconds, 0.0001f, 0.1f);

	// MAVLink: receive the board's pulses / aim point, send our state (rate-capped)
	if (MavDrive && MavDrive->IsOpen())
	{
		MavDrive->Pump(DeltaSeconds, GetActorLocation(), GetActorRotation(), CurrentVelocity);
	}

	if (bAutoSurveyPending || bAutoSurveyActive)
	{
		TickAutoSurvey(DeltaSeconds);
	}

	FRotator NewRotation = GetActorRotation();
	FVector TargetVelocity = FVector::ZeroVector;
	float SpeedMul = 1.0f;
	bool bPhysicsMoved = false;           // the MAVLink thruster model already set velocity + attitude
	const bool bMavDriving = bMavNav && bAutoSurveyActive && !bMavNavEnding && MavDrive && MavDrive->IsOpen();

	if (bMavDriving && MavDrive->DriveMode == EMavDriveMode::Physics)
	{
		// ---- MAVLink, physics: the board's pulse widths -> ESC / servos -> thrust -> motion ----
		FRotator R = GetActorRotation();
		MavDrive->StepPhysics(Dt, R, CurrentVelocity);
		NewRotation = R;
		bPhysicsMoved = true;
		YawRate = 0.0f;
		PitchRate = 0.0f;
	}
	else if (bMavDriving)
	{
		// ---- MAVLink, cheat: fly at the board's line-of-sight aim point at its speed ----
		MavDrive->UpdateActuators(Dt);            // pulses still animate the thruster
		if (MavDrive->HasFreshTarget())
		{
			const FVector To = MavDrive->TargetCm - GetActorLocation();
			const float D = static_cast<float>(To.Size());
			const float Speed = FMath::Clamp(MavDrive->TargetSpeedCms, 0.0f, MavCheatMaxSpeed);
			if (D > 1.0f)
			{
				TargetVelocity = (To / D) * Speed * FMath::Min(1.0f, D / 20.0f);
			}
			SpeedMul = FMath::Max(1.0f, Speed / FMath::Max(MaxSpeed, 1.0f));   // lifts the cap for fast test runs
			NewRotation = FMath::RInterpTo(NewRotation, FRotator(0.0f, MavDrive->TargetYawDeg, 0.0f), Dt, 2.0f);
			NewRotation.Roll = 0.0f;
		}
		YawRate = 0.0f;
		PitchRate = 0.0f;
	}
	else if (CheckpointVideo && CheckpointVideo->IsHolding())
	{
		// ---- video checkpoint: hold station while the clip plays -------------
		// Brake and keep the attitude; no input, no autopilot. The autopilot's clock
		// (AutopilotElapsed, which -autosurveylimit reads) stands still too, so the survey resumes
		// at the same waypoint and the pause does not eat into its time limit.
		CurrentVelocity = FMath::VInterpConstantTo(CurrentVelocity, FVector::ZeroVector, Dt, 2.0f * Acceleration);
		YawRate = 0.0f;
		PitchRate = 0.0f;
	}
	else if (bAutopilot && AutopilotWaypoints.Num() > 0 && !bAutopilotFinished)
	{
		// ---- scripted survey route ----------------------------------------
		AutopilotElapsed += Dt;

		AutopilotIndex = FMath::Clamp(AutopilotIndex, 0, AutopilotWaypoints.Num() - 1);
		const FVector Here = GetActorLocation();

		// ---- survey altitude hold -----------------------------------------
		// Stage B1 flew the whole plot at 1.2 m. Re-derive the target height from whatever
		// is actually under the AUV rather than trusting the waypoint's Z, which is only
		// right if the caller already terrain-followed.
		//
		// This MUST run before the arrival test below. With altitude hold on, the flown Z is
		// reef + AutopilotAltitudeCm, not the waypoint's stored Z; testing a 3-D distance
		// against the stored Z meant a waypoint whose Z was more than AutopilotArriveRadius
		// away from the held height could never be "arrived" and the AUV parked on it
		// forever. The arrival test is therefore horizontal (Size2D) whenever the hold is
		// active - the vertical axis is a servo, not a waypoint to reach.
		float HoldZ = 0.0f;
		bool bHoldValid = false;
		AltitudeAboveReefCm = -1.0f;
		if (bAutopilotHoldAltitude)
		{
			FHitResult Below;
			FCollisionQueryParams Q(SCENE_QUERY_STAT(AUVAltitude), /*bTraceComplex=*/false, this);
			const FVector TraceEnd = Here - FVector(0.0f, 0.0f, FMath::Max(AutopilotAltitudeTraceCm, 50.0f));
			if (GetWorld()->LineTraceSingleByChannel(Below, Here, TraceEnd, ECC_WorldStatic, Q))
			{
				AltitudeAboveReefCm = static_cast<float>(Here.Z - Below.ImpactPoint.Z);
				HoldZ = static_cast<float>(Below.ImpactPoint.Z) + AutopilotAltitudeCm;
				LastAutopilotHoldZ = HoldZ;
				bHasAutopilotHoldZ = true;
				bHoldValid = true;
			}
			else if (bHasAutopilotHoldZ)
			{
				// The reef proxy collision only covers the centre tiles; outside it (and in
				// its holes) the trace misses. Hold the last good height rather than jumping
				// back to the waypoint Z, which would bounce the AUV on every boundary tick.
				HoldZ = LastAutopilotHoldZ;
				bHoldValid = true;
			}
		}

		auto ResolveTarget = [this, HoldZ, bHoldValid](int32 Index)
		{
			FVector T = AutopilotWaypoints[Index];
			if (bHoldValid)
			{
				T.Z = HoldZ;
			}
			return T;
		};

		FVector Target = ResolveTarget(AutopilotIndex);
		FVector ToTarget = Target - Here;

		const float ArriveDist = bHoldValid ? static_cast<float>(ToTarget.Size2D())
			: static_cast<float>(ToTarget.Size());
		if (ArriveDist <= AutopilotArriveRadius)
		{
			if (AutopilotIndex + 1 < AutopilotWaypoints.Num())
			{
				++AutopilotIndex;
			}
			else if (bAutopilotLoop)
			{
				AutopilotIndex = 0;
			}
			else
			{
				bAutopilotFinished = true;
				UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: autopilot route complete after %.1f s"), AutopilotElapsed);
			}
			Target = ResolveTarget(AutopilotIndex);
			ToTarget = Target - Here;
		}

		const float Dist = ToTarget.Size();

		// Heading: aim at the look-at point if one is supplied for this leg, else fly nose-first.
		FVector LookPoint = AutopilotLookAt.IsValidIndex(AutopilotIndex) ? AutopilotLookAt[AutopilotIndex] : Target;
		FVector LookDir = LookPoint - Here;
		if (LookDir.SizeSquared() < FMath::Square(5.0f))
		{
			LookDir = ToTarget.SizeSquared() > 1.0f ? ToTarget : NewRotation.Vector();
		}

		FRotator Desired = LookDir.Rotation();
		// A survey run looks DOWN, not along the leg: at 1.2 m altitude a level camera puts
		// the frame centre 3.8 m out, far past the 1.5 m range where a BLEACHED label is
		// still trustworthy, so nothing useful would ever vote. An explicit per-waypoint
		// look-at still wins - that is how an inspection leg is expressed.
		if (bAutopilotSurveyPitch && !AutopilotLookAt.IsValidIndex(AutopilotIndex))
		{
			Desired.Pitch = AutopilotSurveyPitchDegrees;
		}
		Desired.Pitch = FMath::Clamp(Desired.Pitch, -MaxPitchDegrees, MaxPitchDegrees);
		Desired.Roll = 0.0f;
		NewRotation = FMath::RInterpTo(NewRotation, Desired, Dt, FMath::Max(0.05f, AutopilotTurnSpeed));
		NewRotation.Roll = 0.0f;

		if (!bAutopilotFinished && Dist > KINDA_SMALL_NUMBER)
		{
			const float Cruise = FMath::Clamp(AutopilotSpeed, 1.0f, MaxSpeed);
			const float Ease = (AutopilotSlowRadius > 1.0f && Dist < AutopilotSlowRadius)
				? FMath::Max(0.30f, Dist / AutopilotSlowRadius)
				: 1.0f;
			TargetVelocity = (ToTarget / Dist) * Cruise * Ease;
		}

		// Track the rates so a hand-over back to manual control is not a jolt.
		YawRate = 0.0f;
		PitchRate = 0.0f;
	}
	else
	{
		// ---- rotation: rate targets with exponential damping, roll locked ------
		const float TargetYawRate = InputTurn * YawRateScale;
		const float TargetPitchRate = InputLookUp * PitchRateScale;
		YawRate = FMath::FInterpTo(YawRate, TargetYawRate, Dt, AngularDamping);
		PitchRate = FMath::FInterpTo(PitchRate, TargetPitchRate, Dt, AngularDamping);

		NewRotation.Yaw += YawRate * Dt;
		NewRotation.Pitch = FMath::Clamp(NewRotation.Pitch + PitchRate * Dt, -MaxPitchDegrees, MaxPitchDegrees);
		NewRotation.Roll = 0.0f;

		// ---- translation: inertial 6-DoF, neutrally buoyant --------------------
		const FVector Forward = NewRotation.Vector();
		const FVector Right = FRotationMatrix(NewRotation).GetScaledAxis(EAxis::Y);
		const FVector Up = FVector::UpVector; // vertical thrust is world-up, like a real AUV's vertical thrusters

		FVector Wish = Forward * InputForward + Right * InputRight + Up * InputUp;
		if (Wish.SizeSquared() > 1.0f)
		{
			Wish.Normalize();
		}

		if (bBoost) { SpeedMul *= BoostMultiplier; }
		if (bSlow) { SpeedMul *= SlowMultiplier; }

		TargetVelocity = Wish * MaxSpeed * SpeedMul;
	}

	SetActorRotation(NewRotation);

	if (!bPhysicsMoved)
	{
		if (TargetVelocity.IsNearlyZero())
		{
			CurrentVelocity *= FMath::Exp(-LinearDamping * Dt);
			if (CurrentVelocity.SizeSquared() < 0.25f)
			{
				CurrentVelocity = FVector::ZeroVector;
			}
		}
		else
		{
			CurrentVelocity = FMath::VInterpConstantTo(CurrentVelocity, TargetVelocity, Dt, Acceleration * SpeedMul);
		}

		const float SpeedCap = MaxSpeed * FMath::Max(SpeedMul, 1.0f);
		if (CurrentVelocity.SizeSquared() > FMath::Square(SpeedCap))
		{
			CurrentVelocity = CurrentVelocity.GetSafeNormal() * SpeedCap;
		}
	}

	if (!CurrentVelocity.IsNearlyZero())
	{
		FHitResult Hit;
		AddActorWorldOffset(CurrentVelocity * Dt, /*bSweep=*/true, &Hit);
		if (Hit.bBlockingHit)
		{
			// Slide along the surface instead of sticking to it.
			const FVector Slide = FVector::VectorPlaneProject(CurrentVelocity, Hit.Normal);
			CurrentVelocity = Slide * 0.5f;
			if (Hit.Time < 1.0f)
			{
				AddActorWorldOffset(Slide * Dt * (1.0f - Hit.Time), true);
			}
		}
	}

	UpdateThrusterVisual(Dt);

	// Mouse axes are per-frame deltas: consume them so the AUV stops turning when the mouse stops.
	InputTurn = 0.0f;
	InputLookUp = 0.0f;
}

void AAUVPawn::CalcCamera(float DeltaTime, FMinimalViewInfo& OutResult)
{
	UCameraComponent* Active = bPerceptionView ? PerceptionCamera.Get() : ChaseCamera.Get();
	if (Active)
	{
		Active->GetCameraView(DeltaTime, OutResult);
		return;
	}
	Super::CalcCamera(DeltaTime, OutResult);
}

void AAUVPawn::ToggleCameraView()
{
	bPerceptionView = !bPerceptionView;

	if (PerceptionCamera) { PerceptionCamera->SetActive(bPerceptionView); }
	if (ChaseCamera) { ChaseCamera->SetActive(!bPerceptionView); }

	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		PC->SetViewTargetWithBlend(this, CameraBlendTime);
		if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
		{
			Hud->NotifyCameraChanged(bPerceptionView);
		}
	}
}

void AAUVPawn::ToggleHeadlight()
{
	bHeadlightOn = !bHeadlightOn;
	if (Headlight)
	{
		Headlight->SetVisibility(bHeadlightOn);
	}
}

void AAUVPawn::SetAutopilotPath(const TArray<FVector>& Waypoints, const TArray<FVector>& LookAtTargets, float CruiseSpeed)
{
	AutopilotWaypoints = Waypoints;
	AutopilotLookAt = LookAtTargets;
	bRouteIsSurvey = false;           // StartSurvey sets it again for its own route
	if (CruiseSpeed > 0.0f)
	{
		AutopilotSpeed = CruiseSpeed;
	}
	AutopilotIndex = 0;
	AutopilotElapsed = 0.0f;
	bAutopilotFinished = false;

	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: autopilot path set - %d waypoints, %d look-at targets, %.0f cm/s"),
		AutopilotWaypoints.Num(), AutopilotLookAt.Num(), AutopilotSpeed);
}

void AAUVPawn::StartAutopilot()
{
	AutopilotIndex = 0;
	AutopilotElapsed = 0.0f;
	bAutopilotFinished = false;
	// Forget the previous run's held height: the AUV may have been flown somewhere else.
	bHasAutopilotHoldZ = false;
	LastAutopilotHoldZ = 0.0f;
	bAutopilot = true;
}

void AAUVPawn::StopAutopilot()
{
	bAutopilot = false;
}

void AAUVPawn::ToggleAutopilot()
{
	if (bAutopilot)
	{
		StopAutopilot();
	}
	else if (AutopilotWaypoints.Num() == 0)
	{
		// No scripted route: fly the survey, joining it at the nearest waypoint.
		StartSurvey(false);
	}
	else
	{
		StartAutopilot();
		if (bRouteIsSurvey && CheckpointVideo)
		{
			CheckpointVideo->PlanSurvey(AutopilotIndex, 0.0f);   // the route restarts from waypoint 0
		}
	}
	UE_LOG(LogCoralAUV, Log, TEXT("AUVPawn: autopilot %s"), bAutopilot ? TEXT("ON") : TEXT("OFF"));
}

void AAUVPawn::TriggerCheckpointVideo()
{
	if (CheckpointVideo)
	{
		CheckpointVideo->TriggerOnDemand();
	}
}

void AAUVPawn::CycleHudMode()
{
	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
		{
			Hud->CycleMode();
		}
	}
}

void AAUVPawn::ToggleMinimap()
{
	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
		{
			Hud->ToggleMinimap();
		}
	}
}

void AAUVPawn::ToggleHealthMapView()
{
	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
		{
			Hud->SetHealthMapView(!Hud->IsHealthMapView());
		}
	}
}

void AAUVPawn::ResetHealthMap()
{
	if (LiveSeg)
	{
		LiveSeg->ResetMap();
	}
	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
		{
			Hud->NotifyToast(TEXT("HEALTH MAP RESET"));
		}
	}
}

void AAUVPawn::ToggleWorldOverlay()
{
	AHealthMapOverlayActor* Overlay = nullptr;
	if (UWorld* W = GetWorld())
	{
		if (AAUVGameMode* GM = Cast<AAUVGameMode>(W->GetAuthGameMode()))
		{
			Overlay = GM->GetHealthMapOverlay();
		}
		if (Overlay == nullptr)
		{
			// The map may carry a hand-placed overlay under a different game mode.
			for (TActorIterator<AHealthMapOverlayActor> It(W); It; ++It)
			{
				Overlay = *It;
				break;
			}
		}
	}

	if (Overlay == nullptr)
	{
		UE_LOG(LogCoralAUV, Warning,
			TEXT("AUVPawn: no AHealthMapOverlayActor in the level (is the GameMode override AAUVGameMode?)"));
		return;
	}

	Overlay->ExcludeFromSceneCapture(SegCapture);      // idempotent; never let the model see it
	Overlay->ToggleOverlay();

	if (APlayerController* PC = Cast<APlayerController>(GetController()))
	{
		if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
		{
			Hud->NotifyToast(Overlay->bOverlayVisible ? TEXT("WORLD HEALTH OVERLAY: ON")
				: TEXT("WORLD HEALTH OVERLAY: OFF"));
		}
	}
}
