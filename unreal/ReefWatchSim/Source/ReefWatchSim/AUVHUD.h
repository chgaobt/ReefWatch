// ReefWatchSim.
//
// AAUVHUD - canvas HUD for the live segmentation demo. No UMG. (The menus are Slate, owned by
// AAUVPlayerController; while they are up this HUD draws nothing but the settings preview.)

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/HUD.h"
#include "AUVHUD.generated.h"

class ULiveSegComponent;
class AAUVPawn;
class UFont;
class UTexture;

UENUM(BlueprintType)
enum class EAUVHudMode : uint8
{
	MaskPip      = 0 UMETA(DisplayName = "1 - RGB + mask PIP"),
	OverlayPip   = 1 UMETA(DisplayName = "2 - RGB + overlay PIP"),
	FullSeg      = 2 UMETA(DisplayName = "3 - Full-screen segmentation"),
	Split        = 3 UMETA(DisplayName = "4 - Split RGB | mask"),
	Hidden       = 4 UMETA(DisplayName = "5 - Hidden"),
	/** The game layout: screen A (camera) + screen B (model mask), placed by FReefWatchSettings. */
	Screens      = 5 UMETA(DisplayName = "0 - Two screens: camera + mask")
};

UCLASS(Blueprintable, BlueprintType)
class REEFWATCHSIM_API AAUVHUD : public AHUD
{
	GENERATED_BODY()

public:
	AAUVHUD();

	virtual void DrawHUD() override;

	/** M cycles screens -> 1 -> 2 -> 3 -> 4 -> 5 -> screens. */
	UFUNCTION(BlueprintCallable, Category = "AUV HUD")
	void CycleMode();

	UFUNCTION(BlueprintCallable, Category = "AUV HUD")
	void SetMode(EAUVHudMode NewMode);

	/** Called by the pawn on C so the HUD can flash the new camera name. */
	UFUNCTION(BlueprintCallable, Category = "AUV HUD")
	void NotifyCameraChanged(bool bPerceptionView);

	/** Flash an arbitrary centred toast for CameraToastSeconds (used by N and B). */
	UFUNCTION(BlueprintCallable, Category = "AUV HUD")
	void NotifyToast(const FString& Text);

	/** H - show / hide the bottom-left health minimap. */
	UFUNCTION(BlueprintCallable, Category = "AUV HUD")
	void ToggleMinimap();

	/** Tab - the full health-map view (a large map with its numbers, over the driving view). */
	UFUNCTION(BlueprintCallable, Category = "AUV HUD")
	void SetHealthMapView(bool bOn);

	UFUNCTION(BlueprintPure, Category = "AUV HUD")
	bool IsHealthMapView() const { return bHealthMapView; }

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	EAUVHudMode Mode = EAUVHudMode::MaskPip;

	/** PIP occupies 25 % of screen area: half the width by half the height. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD", meta = (ClampMin = "0.1", ClampMax = "1.0"))
	float PipScale = 0.5f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	float PipMargin = 16.0f;

	/** Alpha the mask is composited at in OVERLAY mode. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD", meta = (ClampMin = "0.0", ClampMax = "1.0"))
	float OverlayAlpha = 0.55f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	float BorderThickness = 2.0f;

	/** How long the camera-mode toast stays up after C. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	float CameraToastSeconds = 1.5f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	bool bDrawClassBars = true;

	//~ 2.5D health minimap (bottom-LEFT; the segmentation inset is bottom-right) ------

	/** H toggles. The minimap is drawn in every HUD mode, including 5 (status only). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD|Map")
	bool bShowMinimap = true;

	/**
	 * Minimap edge as a fraction of canvas HEIGHT (it is square, unlike the 16:9 seg PIP).
	 * Same convention as PipScale, which is a fraction of each screen dimension; 0.30 of
	 * height is ~9 % of screen area, a quarter of what the seg PIP takes.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD|Map", meta = (ClampMin = "0.1", ClampMax = "0.8"))
	float MinimapScale = 0.30f;

	/** Draw the surveyed / bleached / coverage block above the minimap. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD|Map")
	bool bDrawMapStats = true;

	/** Draw the third status line with frame timings (also fills the readouts below). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	bool bDrawPerfLine = true;

	/**
	 * HUD text/chrome scale. 0 = automatic: canvas height / 900, clamped to 1.0 - 2.5,
	 * so the HUD stays legible on a 2K editor viewport instead of rendering as a
	 * one-pixel-tall smear.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD")
	float HudScaleOverride = 0.0f;

	/** The scale actually used this frame. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV HUD")
	float TextScale = 1.0f;

	//~ Perf readouts - updated every DrawHUD so Python can query them during PIE ----

	/** Smoothed viewport frame rate. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV HUD|Perf")
	float ShownFps = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "AUV HUD|Perf")
	float GameThreadMs = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "AUV HUD|Perf")
	float RenderThreadMs = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "AUV HUD|Perf")
	float GpuMs = 0.0f;

	/** Canvas size the HUD last drew at. */
	UPROPERTY(BlueprintReadOnly, Category = "AUV HUD|Perf")
	FVector2D CanvasSize = FVector2D::ZeroVector;

	/**
	 * Write one `AUVPERF` line to the log every this many seconds (0 = off): Unreal fps and
	 * game / render / GPU ms averaged over the interval, plus the live segmentation and
	 * health-map numbers. This is how unattended runs are measured (grep the log).
	 * Override with -auvperf=SECONDS on the command line.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "AUV HUD|Perf", meta = (ClampMin = "0.0"))
	float PerfLogIntervalSeconds = 5.0f;

private:
	ULiveSegComponent* FindSegComponent(AAUVPawn*& OutPawn) const;

	void DrawPanelRGB(float X, float Y, float W, float H, ULiveSegComponent* Seg);
	void DrawPanelMask(float X, float Y, float W, float H, ULiveSegComponent* Seg, bool bOverlayOnRGB);
	void DrawOfflineBox(float X, float Y, float W, float H);
	/** Send-only mode: where the frames go and how fast, in place of the mask. */
	void DrawStreamingBox(float X, float Y, float W, float H, ULiveSegComponent* Seg);
	void DrawBorder(float X, float Y, float W, float H, const FLinearColor& Color);
	/** The 4 health classes (the health map's legend; always 4). */
	void DrawLegend(float X, float Y);
	/** The mask's classes (4 health or the model's native ones, as the server answered). */
	void DrawClassBars(float X, float Y, float W, ULiveSegComponent* Seg);
	void DrawStatusLine(ULiveSegComponent* Seg, AAUVPawn* Pawn);
	void DrawLabel(const FString& Text, float X, float Y, const FLinearColor& Color, float Scale);
	/** Bottom-left minimap + stats + legend. Returns the height it consumed. */
	void DrawMinimap(ULiveSegComponent* Seg, float BottomInset);
	/** The map numbers shared by the inset and the full view. */
	void MapStatLines(ULiveSegComponent* Seg, TArray<FString>& Lines) const;
	/** Screens mode / settings preview: screens A and B where the settings put them. Returns the
	 *  height used in the bottom-left corner (the minimap inset stacks above it). */
	float DrawScreens(ULiveSegComponent* Seg, bool bPreview, float TopLeftInset);
	void DrawScreenPlaceholder(float X, float Y, float W, float H, const FString& Text, float Alpha);
	/** Legend of the MASK's classes (4 health or native, from Seg), shrunk to fit MaxW. */
	void DrawLegendFit(float X, float Y, float MaxW, float Alpha, ULiveSegComponent* Seg);
	/** One-plate status for the screens layout. Returns the plate bottom. */
	float DrawCompactStatus(ULiveSegComponent* Seg, AAUVPawn* Pawn);
	void DrawHealthMapView(ULiveSegComponent* Seg);
	/** A video checkpoint is playing: banner + the clip at its own aspect with the mask over it. */
	void DrawCheckpointView(ULiveSegComponent* Seg, const class UCheckpointVideoComponent* Cp, float Top);
	bool MinimapInsetVisible() const;
	int32 ModeNumber() const;

	UPROPERTY(Transient)
	TObjectPtr<UFont> HudFont;

	UPROPERTY(Transient)
	TObjectPtr<UFont> HudFontSmall;

	void AccumulateAndLogPerf(ULiveSegComponent* Seg, AAUVPawn* Pawn);
	double PerfWindowStart = -1.0;
	int32 PerfFrames = 0;
	double PerfGameMs = 0.0, PerfRenderMs = 0.0, PerfGpuMs = 0.0;
	int32 PerfMasks0 = 0;
	int32 PerfCaptures0 = 0;
	int32 PerfSent0 = 0;
	bool bPerfIntervalFromCmdLine = false;
	/** -hudmode=screens|0..5 applied once (scripted runs start in mode 1 otherwise). */
	bool bHudModeFromCmdLine = false;
	/** Detection-display badge drawn inside screen A (mode, mask age). */
	void DrawCameraBadge(float X, float Y, float W, ULiveSegComponent* Seg, float Alpha);
	/** "SYNCED" / "REAL TIME" / "REAL TIME + MOTION COMP" (+ link state when not streaming). */
	FString DetectModeText(ULiveSegComponent* Seg) const;

	double CameraToastUntil = 0.0;
	FString CameraToastText;
	bool bHealthMapView = false;
	/** Came through the start screen: the inset follows FReefWatchSettings, not bShowMinimap. */
	bool bMenuRun = false;
};
