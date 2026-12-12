// ReefWatchSim.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "AUVGameMode.generated.h"

class AHealthMapOverlayActor;

/**
 * Game mode for the interactive AUV live-segmentation demo. Pawn AAUVPawn, HUD AAUVHUD,
 * controller AAUVPlayerController (the start screen / pause / settings menus).
 * Set this as a PER-MAP override in World Settings; the project default is untouched.
 */
UCLASS(Blueprintable, BlueprintType)
class REEFWATCHSIM_API AAUVGameMode : public AGameModeBase
{
	GENERATED_BODY()

public:
	AAUVGameMode();

	/**
	 * PIE's "Spawn player at: Current Camera Location" works by spawning a temporary
	 * APlayerStartPIE, which AGameModeBase::ChoosePlayerStart_Implementation prefers over
	 * every placed PlayerStart - that is why the demo pawn appeared at the editor camera.
	 * With bPreferPlacedPlayerStart set, a placed PlayerStart always wins, so the demo
	 * starts at PlayerStart_Reef no matter what the editor preference says.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV")
	bool bPreferPlacedPlayerStart = true;

	/** If non-empty, the placed PlayerStart whose name contains this string is preferred. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV")
	FString PreferredPlayerStartName = TEXT("PlayerStart_Reef");

	/**
	 * Spawn the world health-map overlay (B toggles it). One unlit translucent plane over the
	 * DEM; it sizes itself from the first MAP_METRICS the seg component receives.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV")
	bool bSpawnHealthMapOverlay = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV")
	TSubclassOf<AHealthMapOverlayActor> HealthMapOverlayClass;

	/**
	 * Frame-rate cap applied at BeginPlay (0 = uncapped). The splat reef and the PC detection
	 * server share one 8 GB laptop GPU; uncapped (40-90 fps) the viewport leaves the server no
	 * GPU time and segmentation falls to 2-3 fps. 30 leaves headroom for 10 Hz detection.
	 * Dev-PC only: on the real system the KV260 does detection. Set here, not as t.MaxFPS in
	 * DefaultEngine.ini, because UGameUserSettings re-applies its FrameRateLimit (0) on startup
	 * at the ini's priority and silently undoes it. Override per run: -ExecCmds="t.MaxFPS 0".
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV", meta = (ClampMin = "0.0"))
	float MaxFrameRate = 30.0f;

	/** The spawned overlay, or null. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV")
	TObjectPtr<AHealthMapOverlayActor> HealthMapOverlay;

	/** Find (or lazily spawn) the overlay. Used by the pawn's B key. */
	UFUNCTION(BlueprintCallable, Category = "AUV")
	AHealthMapOverlayActor* GetHealthMapOverlay();

	virtual AActor* ChoosePlayerStart_Implementation(AController* Player) override;

	/** Super only copies the start spot's Yaw; this restores its Pitch too. */
	virtual void RestartPlayerAtPlayerStart(AController* NewPlayer, AActor* StartSpot) override;

protected:
	virtual void BeginPlay() override;
};
