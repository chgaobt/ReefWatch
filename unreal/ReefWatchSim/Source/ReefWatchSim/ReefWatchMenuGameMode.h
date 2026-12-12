// ReefWatchSim.
//
// AReefWatchMenuGameMode - the start-screen map. tools\play.bat boots the engine's empty
// /Engine/Maps/Entry with ?game=/Script/ReefWatchSim.ReefWatchMenuGameMode, so the start screen
// comes up without the 2.75 GB reef; Start opens the reef map (AAUVPlayerController). No pawn.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "ReefWatchMenuGameMode.generated.h"

UCLASS()
class REEFWATCHSIM_API AReefWatchMenuGameMode : public AGameModeBase
{
	GENERATED_BODY()

public:
	AReefWatchMenuGameMode();

	/** Nothing to fly here: the controller only shows the menus. */
	virtual void RestartPlayer(AController* NewPlayer) override {}

protected:
	virtual void BeginPlay() override;
};
