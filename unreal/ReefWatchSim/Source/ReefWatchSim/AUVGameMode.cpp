// ReefWatchSim.

#include "AUVGameMode.h"
#include "AUVPawn.h"
#include "AUVHUD.h"
#include "AUVPlayerController.h"
#include "HealthMapOverlayActor.h"
#include "ReefWatchSim.h"
#include "ReefWatchWater.h"
#include "RWWaterProbe.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/SpectatorPawn.h"
#include "GameFramework/PlayerStart.h"
#include "Engine/PlayerStartPIE.h"
#include "EngineUtils.h"
#include "Engine/World.h"
#include "Engine/Engine.h"
#include "HAL/IConsoleManager.h"

AAUVGameMode::AAUVGameMode()
{
	DefaultPawnClass = AAUVPawn::StaticClass();
	HUDClass = AAUVHUD::StaticClass();
	PlayerControllerClass = AAUVPlayerController::StaticClass();   // start screen, pause menu, settings
	SpectatorClass = nullptr;
	bStartPlayersAsSpectators = false;
	DefaultPlayerName = FText::FromString(TEXT("AUV Pilot"));
	HealthMapOverlayClass = AHealthMapOverlayActor::StaticClass();
}

void AAUVGameMode::BeginPlay()
{
	Super::BeginPlay();
	GetHealthMapOverlay();

	// The water look (MPC_Water instance values + fog/snow/surface actors) for this run:
	// -water=<key>, else the saved setting, else "training". Asset defaults stay untouched.
	FReefWatchWater::ApplyStartup(GetWorld());
	ARWWaterProbe::SpawnIfRequested(GetWorld());

	IConsoleVariable* MaxFps = IConsoleManager::Get().FindConsoleVariable(TEXT("t.MaxFPS"));
	const uint32 SetBy = MaxFps ? (static_cast<uint32>(MaxFps->GetFlags()) & ECVF_SetByMask) : 0u;
	if (MaxFps && SetBy >= static_cast<uint32>(ECVF_SetByCommandline))
	{
		// someone asked for a value explicitly (-ExecCmds / console): keep it
		UE_LOG(LogCoralAUV, Log, TEXT("AUVGameMode: keeping t.MaxFPS = %.0f set on the command line / console"), MaxFps->GetFloat());
	}
	else if (GEngine && MaxFrameRate > 0.0f)
	{
		GEngine->SetMaxFPS(MaxFrameRate);
		UE_LOG(LogCoralAUV, Log, TEXT("AUVGameMode: frame rate capped at %.0f fps (GPU headroom for the detection server; -ExecCmds=\"t.MaxFPS 0\" uncaps)"),
			MaxFrameRate);
	}
}

AHealthMapOverlayActor* AAUVGameMode::GetHealthMapOverlay()
{
	if (!bSpawnHealthMapOverlay)
	{
		return nullptr;
	}
	if (HealthMapOverlay != nullptr)
	{
		return HealthMapOverlay;
	}

	UWorld* W = GetWorld();
	if (W == nullptr)
	{
		return nullptr;
	}

	// A level may already carry a hand-placed overlay; prefer that over spawning a second one.
	for (TActorIterator<AHealthMapOverlayActor> It(W); It; ++It)
	{
		HealthMapOverlay = *It;
		break;
	}

	if (HealthMapOverlay == nullptr)
	{
		FActorSpawnParameters Params;
		Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
		Params.ObjectFlags |= RF_Transient;
		UClass* Cls = HealthMapOverlayClass ? HealthMapOverlayClass.Get()
			: AHealthMapOverlayActor::StaticClass();
		HealthMapOverlay = W->SpawnActor<AHealthMapOverlayActor>(Cls, FVector::ZeroVector,
			FRotator::ZeroRotator, Params);
	}

	if (HealthMapOverlay)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("AUVGameMode: health-map overlay ready (press B to show it)"));
	}
	else
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("AUVGameMode: could not spawn the health-map overlay"));
	}
	return HealthMapOverlay;
}

AActor* AAUVGameMode::ChoosePlayerStart_Implementation(AController* Player)
{
	if (bPreferPlacedPlayerStart)
	{
		if (UWorld* W = GetWorld())
		{
			APlayerStart* Fallback = nullptr;
			for (TActorIterator<APlayerStart> It(W); It; ++It)
			{
				APlayerStart* Start = *It;
				if (Start == nullptr || Start->IsA<APlayerStartPIE>())
				{
					continue; // the temporary "play from here" start: never preferred
				}
				if (Fallback == nullptr)
				{
					Fallback = Start;
				}
				bool bNameMatches = !PreferredPlayerStartName.IsEmpty()
					&& Start->GetName().Contains(PreferredPlayerStartName);
#if WITH_EDITOR
				// The outliner label (what the level designer typed) is not the object name.
				bNameMatches = bNameMatches || (!PreferredPlayerStartName.IsEmpty()
					&& Start->GetActorLabel().Contains(PreferredPlayerStartName));
#endif
				if (bNameMatches)
				{
					UE_LOG(LogCoralAUV, Log, TEXT("AUVGameMode: spawning at placed PlayerStart '%s'"), *Start->GetName());
					return Start;
				}
			}
			if (Fallback)
			{
				UE_LOG(LogCoralAUV, Log, TEXT("AUVGameMode: spawning at placed PlayerStart '%s'"), *Fallback->GetName());
				return Fallback;
			}
		}
	}

	return Super::ChoosePlayerStart_Implementation(Player);
}

void AAUVGameMode::RestartPlayerAtPlayerStart(AController* NewPlayer, AActor* StartSpot)
{
	Super::RestartPlayerAtPlayerStart(NewPlayer, StartSpot);

	// AGameModeBase drops the start spot's PITCH (it only copies Yaw). The demo start pose
	// is pitched -23 deg so the reef fills the frame, so put the pitch back.
	if (NewPlayer && StartSpot)
	{
		if (APawn* P = NewPlayer->GetPawn())
		{
			FRotator R = StartSpot->GetActorRotation();
			R.Roll = 0.0f;
			P->SetActorRotation(R);
			if (NewPlayer->IsA<APlayerController>())
			{
				NewPlayer->SetControlRotation(R);
			}
			UE_LOG(LogCoralAUV, Log, TEXT("AUVGameMode: pawn placed at %s rot (P=%.1f Y=%.1f)"),
				*P->GetActorLocation().ToCompactString(), R.Pitch, R.Yaw);

			// Keep the world overlay out of the perception capture the moment the pawn
			// exists (the overlay also does this itself on its first tick).
			if (AAUVPawn* AUV = Cast<AAUVPawn>(P))
			{
				if (AHealthMapOverlayActor* Overlay = GetHealthMapOverlay())
				{
					Overlay->ExcludeFromSceneCapture(AUV->SegCapture);
					Overlay->bCaptureExcluded = true;
				}
			}
		}
	}
}
