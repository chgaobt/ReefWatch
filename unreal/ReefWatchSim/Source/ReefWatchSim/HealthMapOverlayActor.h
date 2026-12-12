// ReefWatchSim.
//
// AHealthMapOverlayActor - the running 2.5D health map painted flat over the reef.
//
// One unlit translucent plane covering the DEM's extent, sitting OverlayHeightOffsetCm above
// the DEM's mean height, textured with ULiveSegComponent::MinimapTexture. The minimap's alpha
// is 0 on unsurveyed cells, so the plane only shows where the AUV has actually looked.
//
// It must never be visible to the perception camera's SceneCapture: the segmentation model
// would then be classifying its own previous output. `bHiddenInSceneCapture` on the mesh does
// that globally, and the actor is additionally added to SegCapture->HiddenActors.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "HealthMapOverlayActor.generated.h"

class UStaticMeshComponent;
class UMaterialInstanceDynamic;
class ULiveSegComponent;
class UTexture2D;

UCLASS(Blueprintable, BlueprintType)
class REEFWATCHSIM_API AHealthMapOverlayActor : public AActor
{
	GENERATED_BODY()

public:
	AHealthMapOverlayActor();

	/** The plane. 100 uu engine plane scaled to the DEM extent. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Overlay")
	TObjectPtr<UStaticMeshComponent> Plane;

	/** B toggles this. Starts hidden so it costs nothing until asked for. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay")
	bool bOverlayVisible = false;

	/**
	 * Height above the DEM's **mean** reef height, cm.
	 *
	 * The plane is flat and the reef is not: on Tabuhan P1 the DEM runs from -612 cm to
	 * -393 cm about a mean of -513 cm, so the old 5 cm offset put the plane 120 cm BELOW the
	 * tallest bommies and the overlay was simply buried - it only showed over the parts of
	 * the plot that happen to sit below the mean, which reads as "the map is wrong" rather
	 * than "the plane is too low". 130 cm clears the whole canopy here (mean + 130 = -383 cm
	 * vs a -393 cm maximum). It is a flat sheet floating over the reef by construction; a
	 * per-cell displaced mesh would be the real fix.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay")
	float OverlayHeightOffsetCm = 130.0f;

	/** Extra opacity multiplier applied on top of the minimap's own alpha. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay", meta = (ClampMin = "0.0", ClampMax = "1.0"))
	float OverlayOpacity = 0.75f;

	/**
	 * Texture orientation. The minimap image is north-up (row 0 = largest world X, column 0 =
	 * smallest world Y), but the engine Plane's UV winding has NOT been verified in PIE, so
	 * these mirror the plane about its own centre along world X / Y. UE reverses the cull
	 * mode automatically for a negative-determinant transform, so a mirrored plane stays
	 * visible. Compare a known colony against the HUD minimap and flip if it reads mirrored.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay")
	bool bMirrorAlongX = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay")
	bool bMirrorAlongY = false;

	/**
	 * Rotation of the texture about the plane's normal, degrees (0 / 90 / 180 / 270).
	 *
	 * A mirror cannot fix a 90-degree error. The minimap image is built with u = world +Y
	 * and v = world -X (row 0 = largest X), while the engine Plane's UVs run along its own
	 * local X. The two therefore differ by a quarter turn, which no combination of
	 * bMirrorAlongX / bMirrorAlongY can undo - mirrors only flip an axis, they never swap
	 * the two. Applied as actor yaw in ApplyExtent, with the extent swapped to match so a
	 * non-square DEM still lands on the right footprint.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay", meta = (ClampMin = "0.0", ClampMax = "270.0"))
	float OverlayYawDeg = 90.0f;

	/** How often the actor polls the seg component for a new minimap, seconds. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Overlay")
	float PollInterval = 0.2f;

	/** True once a DEM extent has been received and the plane has been sized. */
	UPROPERTY(BlueprintReadOnly, Category = "Overlay")
	bool bExtentApplied = false;

	/** True once this actor has been added to the perception capture's HiddenActors. */
	UPROPERTY(BlueprintReadOnly, Category = "Overlay")
	bool bCaptureExcluded = false;

	UFUNCTION(BlueprintCallable, Category = "Overlay")
	void SetOverlayVisible(bool bVisible);

	UFUNCTION(BlueprintCallable, Category = "Overlay")
	void ToggleOverlay();

	/** Hide from the given SceneCapture as well as globally (called by the game mode). */
	UFUNCTION(BlueprintCallable, Category = "Overlay")
	void ExcludeFromSceneCapture(class USceneCaptureComponent2D* Capture);

protected:
	virtual void BeginPlay() override;
	virtual void Tick(float DeltaSeconds) override;

private:
	ULiveSegComponent* FindSeg() const;
	void ApplyExtent(const struct FAUVMapMetrics& Metrics);
	void PushTexture(UTexture2D* Texture);

	UPROPERTY(Transient)
	TObjectPtr<UMaterialInstanceDynamic> OverlayMID;

	float PollAccumulator = 0.0f;
	int32 LastMinimapSerial = -1;
	bool bLoggedMaterialFailure = false;
};
