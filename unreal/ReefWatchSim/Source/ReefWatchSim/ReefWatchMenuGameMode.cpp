// ReefWatchSim.

#include "ReefWatchMenuGameMode.h"
#include "AUVHUD.h"
#include "AUVPlayerController.h"
#include "ReefWatchSim.h"

#include "Engine/Engine.h"

AReefWatchMenuGameMode::AReefWatchMenuGameMode()
{
	DefaultPawnClass = nullptr;
	SpectatorClass = nullptr;
	PlayerControllerClass = AAUVPlayerController::StaticClass();
	// the HUD draws the two-screen preview behind the Settings page
	HUDClass = AAUVHUD::StaticClass();
	bStartPlayersAsSpectators = false;
}

void AReefWatchMenuGameMode::BeginPlay()
{
	Super::BeginPlay();
	if (GEngine)
	{
		GEngine->SetMaxFPS(60.0f);                  // a menu needs no more; the reef map caps at 30
	}
	UE_LOG(LogCoralAUV, Log, TEXT("MenuGameMode: start-screen map"));
}
