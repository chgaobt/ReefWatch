// ReefWatchSim.

#include "HealthMapOverlayActor.h"
#include "AUVPawn.h"
#include "LiveSegComponent.h"
#include "ReefWatchSim.h"

#include "Components/StaticMeshComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "Materials/MaterialInterface.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Kismet/GameplayStatics.h"

namespace CoralOverlay
{
	// Widget3DPassThrough_Translucent is the engine's unlit, translucent "just show me this
	// texture" material (UWidgetComponent uses it for world-space widgets, see
	// Engine/Source/Runtime/UMG/Private/Components/WidgetComponent.cpp:656). Its texture
	// parameter is named "SlateUI" (same file, line 1612). Using a shipped engine asset means
	// this actor needs no content of its own.
	static const TCHAR* MaterialPath =
		TEXT("/Engine/EngineMaterials/Widget3DPassThrough_Translucent.Widget3DPassThrough_Translucent");
	static const TCHAR* TextureParam = TEXT("SlateUI");
	static const TCHAR* PlanePath = TEXT("/Engine/BasicShapes/Plane.Plane");

	/** The engine Plane is 100 x 100 uu, so world cm / 100 is the scale. */
	static constexpr float PlaneSizeUU = 100.0f;
}

AHealthMapOverlayActor::AHealthMapOverlayActor()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PostUpdateWork;

	Plane = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("OverlayPlane"));
	SetRootComponent(Plane);
	Plane->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Plane->SetCollisionProfileName(TEXT("NoCollision"));
	Plane->SetCastShadow(false);
	Plane->bCastDynamicShadow = false;
	Plane->bAffectDynamicIndirectLighting = false;
	Plane->bAffectDistanceFieldLighting = false;
	Plane->SetGenerateOverlapEvents(false);
	Plane->SetMobility(EComponentMobility::Movable);

	// THE important flag: the perception SceneCapture must never see the overlay, or the
	// segmentation model would be fed its own output. This hides the component from every
	// scene capture in the level, not just the AUV's.
	Plane->bHiddenInSceneCapture = true;

	Plane->SetVisibility(false);
}

void AHealthMapOverlayActor::BeginPlay()
{
	Super::BeginPlay();

	if (Plane && Plane->GetStaticMesh() == nullptr)
	{
		if (UStaticMesh* Mesh = LoadObject<UStaticMesh>(nullptr, CoralOverlay::PlanePath))
		{
			Plane->SetStaticMesh(Mesh);
		}
	}

	if (UMaterialInterface* Base = LoadObject<UMaterialInterface>(nullptr, CoralOverlay::MaterialPath))
	{
		OverlayMID = UMaterialInstanceDynamic::Create(Base, this);
		if (OverlayMID && Plane)
		{
			Plane->SetMaterial(0, OverlayMID);
		}
	}
	if (OverlayMID == nullptr && !bLoggedMaterialFailure)
	{
		bLoggedMaterialFailure = true;
		UE_LOG(LogCoralAUV, Warning,
			TEXT("HealthMapOverlayActor: could not load %s - the B overlay will be blank"),
			CoralOverlay::MaterialPath);
	}

	Plane->SetVisibility(bOverlayVisible);

	UE_LOG(LogCoralAUV, Log,
		TEXT("HealthMapOverlayActor: ready (hidden until B); hidden-in-scene-capture = %s"),
		Plane && Plane->bHiddenInSceneCapture ? TEXT("yes") : TEXT("NO - the model would see it!"));
}

void AHealthMapOverlayActor::SetOverlayVisible(bool bVisible)
{
	bOverlayVisible = bVisible;
	if (Plane)
	{
		Plane->SetVisibility(bVisible);
	}
}

void AHealthMapOverlayActor::ToggleOverlay()
{
	SetOverlayVisible(!bOverlayVisible);
}

void AHealthMapOverlayActor::ExcludeFromSceneCapture(USceneCaptureComponent2D* Capture)
{
	if (Capture == nullptr)
	{
		return;
	}
	// Belt and braces alongside bHiddenInSceneCapture: an explicit HiddenActors entry also
	// covers a Blueprint subclass that adds its own primitives.
	Capture->HiddenActors.AddUnique(this);
}

ULiveSegComponent* AHealthMapOverlayActor::FindSeg() const
{
	UWorld* W = GetWorld();
	if (W == nullptr)
	{
		return nullptr;
	}
	if (APlayerController* PC = W->GetFirstPlayerController())
	{
		if (APawn* P = PC->GetPawn())
		{
			if (AAUVPawn* AUV = Cast<AAUVPawn>(P))
			{
				return AUV->GetLiveSeg();
			}
			return P->FindComponentByClass<ULiveSegComponent>();
		}
	}
	return nullptr;
}

void AHealthMapOverlayActor::ApplyExtent(const FAUVMapMetrics& M)
{
	if (M.GridNX <= 0 || M.GridNY <= 0 || M.GridCellCm <= 0.0f)
	{
		return;
	}

	// The DEM grid: world_x = origin.X + (ix + 0.5) * cell, ix in [0, nx).
	const float ExtentXCm = M.GridNX * M.GridCellCm;
	const float ExtentYCm = M.GridNY * M.GridCellCm;
	const FVector Centre(M.GridOriginCm.X + 0.5f * ExtentXCm,
		M.GridOriginCm.Y + 0.5f * ExtentYCm,
		M.MeanHeightCm + OverlayHeightOffsetCm);

	// Quantise the yaw to the four right angles this can legitimately need, then decide
	// whether the plane's own X/Y extents have to be swapped: at 90/270 the plane's local X
	// spans world Y. (Square DEMs make this invisible, which is exactly how a 90-degree
	// error would survive to the demo.)
	const int32 YawSteps = ((FMath::RoundToInt(OverlayYawDeg / 90.0f) % 4) + 4) % 4;
	const float Yaw = 90.0f * YawSteps;
	const bool bSwapAxes = (YawSteps == 1 || YawSteps == 3);

	SetActorLocation(Centre);
	SetActorRotation(FRotator(0.0f, Yaw, 0.0f));
	if (Plane)
	{
		const float LocalXCm = bSwapAxes ? ExtentYCm : ExtentXCm;
		const float LocalYCm = bSwapAxes ? ExtentXCm : ExtentYCm;
		Plane->SetRelativeScale3D(FVector(
			(LocalXCm / CoralOverlay::PlaneSizeUU) * (bMirrorAlongX ? -1.0f : 1.0f),
			(LocalYCm / CoralOverlay::PlaneSizeUU) * (bMirrorAlongY ? -1.0f : 1.0f),
			1.0f));
	}

	if (!bExtentApplied)
	{
		UE_LOG(LogCoralAUV, Log,
			TEXT("HealthMapOverlayActor: DEM extent %.0f x %.0f cm centred at (%.1f, %.1f), z %.1f cm ")
			TEXT("(mean reef %.1f + %.1f), yaw %.0f deg, mirror X=%d Y=%d"),
			ExtentXCm, ExtentYCm, Centre.X, Centre.Y, Centre.Z, M.MeanHeightCm, OverlayHeightOffsetCm,
			Yaw, bMirrorAlongX ? 1 : 0, bMirrorAlongY ? 1 : 0);
	}
	bExtentApplied = true;
}

void AHealthMapOverlayActor::PushTexture(UTexture2D* Texture)
{
	if (OverlayMID && Texture)
	{
		OverlayMID->SetTextureParameterValue(CoralOverlay::TextureParam, Texture);
		// Only takes effect if the material exposes an "Opacity" scalar; the engine's
		// Widget3DPassThrough_Translucent may not, in which case the minimap's own alpha
		// channel (0 on unsurveyed reef) is what governs - which is the behaviour we want.
		OverlayMID->SetScalarParameterValue(TEXT("Opacity"), OverlayOpacity);
	}
}

void AHealthMapOverlayActor::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	PollAccumulator += DeltaSeconds;
	if (PollAccumulator < FMath::Max(PollInterval, 0.02f))
	{
		return;
	}
	PollAccumulator = 0.0f;

	// Exclude ourselves from the AUV's capture as soon as the pawn exists. This runs even
	// while hidden, so the exclusion is always in place before the overlay can be shown.
	if (!bCaptureExcluded)
	{
		if (UWorld* W = GetWorld())
		{
			if (APlayerController* PC = W->GetFirstPlayerController())
			{
				if (AAUVPawn* AUV = Cast<AAUVPawn>(PC->GetPawn()))
				{
					ExcludeFromSceneCapture(AUV->SegCapture);
					bCaptureExcluded = true;
				}
			}
		}
	}

	// Nothing else to do while hidden: the overlay is a demo aid, not a simulation input.
	if (!bOverlayVisible)
	{
		return;
	}

	ULiveSegComponent* Seg = FindSeg();
	if (Seg == nullptr)
	{
		return;
	}

	if (Seg->MapMetrics.bValid && (!bExtentApplied || Seg->MapMetrics.GridNX != 0))
	{
		ApplyExtent(Seg->MapMetrics);
	}

	if (Seg->MinimapSerial != LastMinimapSerial && Seg->GetMinimapTexture() != nullptr)
	{
		LastMinimapSerial = Seg->MinimapSerial;
		PushTexture(Seg->GetMinimapTexture());
	}
}
