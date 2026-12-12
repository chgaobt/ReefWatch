// ReefWatchSim.
//
// ULiveSegComponent - drives the AUV perception SceneCapture, reads it back off the
// GPU without ever blocking the game thread, ships it to the Python segmentation
// server over TCP on a worker thread, and publishes the returned mask as a
// UTexture2D plus a handful of Blueprint-readable statistics for the HUD.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "ReefWatchSettings.h"
#include "LiveSegComponent.generated.h"

class UCameraComponent;
class USceneCaptureComponent2D;
class UTexture2D;
class FSegNetClient;
class FSegReadbackPool;
struct FSegResultFrame;

/**
 * One frame of the server's running 2.5D coral-health map (PROTOCOL.md v2, TLV block 4).
 *
 * Areas are in square metres of REEF SURFACE, not screen area: every 5 cm DEM cell the
 * segmentation has voted on contributes 0.0025 m2. `Coverage` is surveyed cells over the
 * cells the DEM says hold reef, so it reaches 1.0 only after the whole 15 x 15 m plot has
 * been flown. Because the server folds a frame into the map AFTER answering it, these
 * numbers describe the frame before the mask currently on screen.
 */
USTRUCT(BlueprintType)
struct REEFWATCHSIM_API FAUVMapMetrics
{
	GENERATED_BODY()

	/** False until the first MAP_METRICS block has been parsed. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") bool bValid = false;

	/** frame_id the map last folded in. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") int32 FrameId = 0;

	/** Frames accumulated since the last reset. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") int32 Frames = 0;

	/** Reef area with at least MinVotes of evidence, m2. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") float SurveyedAreaM2 = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Map") int32 SurveyedCells = 0;

	/** Surveyed cells / reef cells, 0..1. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") float CoverageFraction = 0.0f;

	/** Reef area whose winning class is BLEACHED, m2. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") float BleachedAreaM2 = 0.0f;

	/** BleachedAreaM2 / SurveyedAreaM2, 0..1. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") float BleachedFraction = 0.0f;

	/** [LIVE, BLEACHED, DEGRADED, OTHER] surveyed area, m2. Always 4 entries. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") TArray<float> ClassAreaM2;

	UPROPERTY(BlueprintReadOnly, Category = "Map") int32 CellsUpdated = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Map") int32 RaysCast = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Map") int32 RaysHit = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Map") float HitRate = 0.0f;

	/** Grid cell the camera was over, or (-1,-1). */
	UPROPERTY(BlueprintReadOnly, Category = "Map") FIntPoint AgentCell = FIntPoint(-1, -1);

	/** Server-side HealthMap.update() + minimap time, ms. */
	UPROPERTY(BlueprintReadOnly, Category = "Map") float MapMs = 0.0f;

	//~ Ground truth - only when the server was started with --gt -----------------------
	UPROPERTY(BlueprintReadOnly, Category = "Map|GT") bool bHasGroundTruth = false;
	UPROPERTY(BlueprintReadOnly, Category = "Map|GT") float GtIoU = 0.0f;
	UPROPERTY(BlueprintReadOnly, Category = "Map|GT") float GtPrecision = 0.0f;
	UPROPERTY(BlueprintReadOnly, Category = "Map|GT") float GtRecall = 0.0f;
	UPROPERTY(BlueprintReadOnly, Category = "Map|GT") float GtAreaM2 = 0.0f;

	//~ DEM extent - what AHealthMapOverlayActor sizes itself from ----------------------
	UPROPERTY(BlueprintReadOnly, Category = "Map|Grid") int32 GridNX = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Map|Grid") int32 GridNY = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Map|Grid") float GridCellCm = 0.0f;
	/** World cm of the grid's (0,0) corner: X = origin.X + (ix+0.5)*cell. */
	UPROPERTY(BlueprintReadOnly, Category = "Map|Grid") FVector2D GridOriginCm = FVector2D::ZeroVector;
	/** Mean DEM height over the filled cells, world cm. */
	UPROPERTY(BlueprintReadOnly, Category = "Map|Grid") float MeanHeightCm = 0.0f;
	UPROPERTY(BlueprintReadOnly, Category = "Map|Grid") int32 ReefCells = 0;
};

/**
 * The board's current navigation command (NAV_COMMAND, TLV block 10; board/docs/NAVIGATION.md).
 * Game thread only: parsed in PumpResults, read by AAUVPawn's board-driven survey.
 */
struct FBoardNavCommand
{
	/** False until a NAV_COMMAND has been parsed. */
	bool bValid = false;
	/** Command number, increasing over the board's lifetime (never 0 mod 256). */
	int32 Seq = 0;
	/** Mission number; a new one starts after each RESET_MAP. */
	int32 Mission = 0;
	/** DESCEND, TRANSIT, SURVEY_PATCH or DONE. */
	FString State;
	float SpeedCms = 0.0f;
	/** Pawn targets, world cm, flown in order; empty for DONE. */
	TArray<FVector> Waypoints;
	/** Patch being transited to / surveyed (row-major index), -1 for none. */
	int32 PatchIndex = -1;
	int32 PatchesDone = 0;
	int32 PatchesTotal = 0;
	/** DONE: stop the autopilot, the survey is over. */
	bool bEnd = false;
};

UCLASS(ClassGroup = (CoralAUV), Blueprintable, BlueprintType, meta = (BlueprintSpawnableComponent))
class REEFWATCHSIM_API ULiveSegComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	ULiveSegComponent();

	//~ Configuration -------------------------------------------------------

	/** Master switch. When false nothing is captured and no socket is opened. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg")
	bool bSegEnabled = true;

	/**
	 * Runtime capture gate, set by AAUVPlayerController: false while the start screen or the
	 * loading page is up, so nothing is captured, sent to the detection server or recorded
	 * before the player presses Start. The socket stays connected. True by default (scripted
	 * runs and other controllers capture from the first tick, as before).
	 */
	UPROPERTY(BlueprintReadWrite, Transient, Category = "Live Seg")
	bool bCaptureEnabled = true;

	/**
	 * Set by the HUD while screen A (the camera view) is shown: every captured frame is then
	 * also kept as `CameraTexture`, an sRGB copy of exactly the pixels sent to the model. (The
	 * capture render target itself is RTF_RGBA8 and draws one gamma too bright, see
	 * bRenderTargetSRGB.) Costs one 0.9 MB copy + upload per captured frame, no GPU render.
	 */
	bool bWantCameraTexture = false;

	/** Render target / network frame width. Must match the server's expectation. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg")
	int32 CaptureWidth = 640;

	/** Render target / network frame height. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg")
	int32 CaptureHeight = 360;

	/**
	 * How often the SceneCapture is asked to render + read back (Hz).
	 * 10 Hz is the demo default: a capture is a second full render of the reef, and the
	 * server tops out near 10-25 fps while PIE is competing for the same GPU.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg", meta = (ClampMin = "0.5", ClampMax = "60.0"))
	float CaptureHz = 10.0f;

	/** Capture rate used while the segmentation server is not connected. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg", meta = (ClampMin = "0.5", ClampMax = "60.0"))
	float IdleCaptureHz = 2.0f;

	/** Segmentation server host (PROTOCOL.md: 127.0.0.1). */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg")
	FString ServerHost = TEXT("127.0.0.1");

	/** Segmentation server port (PROTOCOL.md: 5556). */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg")
	int32 ServerPort = 5556;

	/**
	 * One-way streaming to the Kria KV260 (docs/FPGA_INTERFACE.md, board/README.md): every
	 * newest frame + capture pose goes out as a CSG2 request at CaptureHz and nothing is ever
	 * awaited or read back - the board runs detection and the health map and keeps the results.
	 * The HUD shows a STREAMING box instead of the mask. Off (default) = the request/response
	 * client, unchanged. Command line: -sendonly, -segserver=<ip> (ServerHost), -segport=<n>.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg")
	bool bSendOnly = false;

	/** No response for this long -> bOnline goes false (PROTOCOL.md: 2000 ms). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg", meta = (ClampMin = "0.2"))
	float OfflineTimeoutSeconds = 2.0f;

	/**
	 * Real-time detection display (streaming): a connection that answers nothing for this long
	 * while requests are outstanding is dropped and reconnected; the HUD shows OFFLINE after
	 * the same time without a mask. Replaces the 2 s per-request deadline of the synced mode.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg", meta = (ClampMin = "1.0"))
	float StreamLivenessSeconds = 5.0f;

	/**
	 * Motion compensation: reef height (world Z, cm) used when the downward trace from the
	 * camera finds no collision (Proxy_Collision covers the centre tiles only) and the map has
	 * not reported the DEM's mean height yet. -513 cm is the Tabuhan P1 DEM mean.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg|Detection display")
	float FallbackReefZCm = -513.0f;

	/**
	 * Copy the perception camera's PostProcessSettings / blend weight onto the capture
	 * every time we capture, so the network view matches what the pilot sees.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg")
	bool bMirrorCameraPostProcess = true;

	/**
	 * Exposure compensation applied to the SceneCapture only.
	 * LEVEL_PREP.md section 5: a SceneCapture2D resolves the level's manual exposure
	 * darker than the main view; +0.70 EV brought a 1280x720 capture to 13.8/255 mean
	 * abs diff against the PIE game view. Applied AFTER the camera post-process mirror.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg")
	float CaptureExposureBias = 0.70f;

	/** Set false to let the capture inherit the camera's / volume's exposure bias untouched. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg")
	bool bOverrideCaptureExposureBias = true;

	/**
	 * Use RTF_RGBA8_SRGB instead of RTF_RGBA8 for the capture render target.
	 * LEAVE THIS FALSE. RTF_RGBA8 is the format validated in PHASE4_PROBES.md - its bytes are
	 * already display-encoded, which is exactly what the segmentation model expects. Measured:
	 * switching to RTF_RGBA8_SRGB makes the hardware encode a second time and the frame that
	 * goes on the wire jumps from mean RGB (82.7, 146.8, 124.0) to (152.9, 199.4, 185.0),
	 * i.e. it corrupts the model input. The cost of leaving it false is cosmetic: the RGB
	 * panel in HUD modes 2/3/4 is drawn one gamma too bright.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg|Advanced")
	bool bRenderTargetSRGB = false;

	/**
	 * SRGB flag on the mask UTexture2D. MUST be true: the palette bytes are display-encoded,
	 * and with SRGB=false the canvas treated them as linear and drew LIVE (0,200,80) as
	 * (0,229,152) and OTHER (60,60,200) as (133,133,229). With SRGB=true the drawn pixels are
	 * byte-exact against PROTOCOL.md (measured).
	 */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg|Advanced")
	bool bSegTextureSRGB = true;

	//~ 2.5D health map (protocol v2) ---------------------------------------

	/**
	 * Speak CSG2 (protocol v2) rather than CSEG v1. v2 carries the SegCapture pose, so the
	 * server can run the 2.5D health map. Set false to force v1 (no map at all).
	 */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg|Map")
	bool bUseProtocolV2 = true;

	/**
	 * If the server never answers a CSG2 request - which is exactly what a pre-Stage-B2
	 * live_seg_server.py does, it drops the connection on the unknown magic - fall back to
	 * CSEG v1 for the rest of the session instead of reconnecting forever.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Live Seg|Map")
	bool bFallbackToV1OnError = true;

	/**
	 * Send POSE_VALID so the server accumulates the map. Turning this off leaves the
	 * segmentation running with the map frozen (the HUD keeps showing the last minimap).
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg|Map")
	bool bMapEnabled = true;

	/**
	 * How often WANT_MINIMAP is set, Hz. The render + PNG encode is ~18 ms server-side, so
	 * asking every frame would eat a third of the 15 Hz budget (STAGE_B1 section 8.3); the
	 * server caps its own render rate as well.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg|Map", meta = (ClampMin = "0.2", ClampMax = "15.0"))
	float MinimapHz = 5.0f;

	/** Log the SegCapture basis (forward/right/up + the pixel-(320,180) ray) on the first capture. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Live Seg|Map")
	bool bLogCaptureBasisOnce = true;

	//~ Live state (read by the HUD) ---------------------------------------

	/** True while the server is connected AND answering inside OfflineTimeoutSeconds. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	bool bOnline = false;

	/** Model forward time reported by the server for the last frame (ms). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	float LastInferMs = 0.0f;

	/** Server-side receive->send time for the last frame (ms). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	float LastServerTotalMs = 0.0f;

	/** Smoothed rate at which masks are actually arriving. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	float SegFps = 0.0f;

	/** [LIVE, BLEACHED, DEGRADED, OTHER] pixel fractions. Always 4 entries. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	TArray<float> ClassFrac;

	/**
	 * The classes of the mask on screen B, as the server answered: 4 health classes, or the
	 * model's native classes when the server honoured "Mask classes: 7" (CLASS_FRAC_NATIVE).
	 * Names / colours come from SERVER_INFO, else a built-in table. Same length, always >= 4.
	 */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	TArray<float> MaskClassFrac;
	TArray<FString> MaskClassNames;
	TArray<FLinearColor> MaskClassColors;

	/** [mean_max_prob, mean_entropy, mean_p_bleached, seg_fps_server]. Always 4 entries. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	TArray<float> Stats;

	/** Frame id of the most recently applied mask. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	int32 FrameId = 0;

	/** Measured send->receive round trip for the last mask (ms). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	float LatencyMs = 0.0f;

	/** True end-to-end age: capture -> mask on screen (ms). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	float TextureAgeMs = 0.0f;

	/** Server replies received since play began (every reply, including ones superseded in the same tick). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	int32 MasksReceived = 0;

	/** SceneCaptures issued since play began. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	int32 CapturesIssued = 0;

	/** Frames dropped because the worker was still busy (single in-flight request). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	int32 DroppedFrames = 0;

	/** Send-only: requests completely written to the socket since play began. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	int32 FramesSent = 0;

	/** Frames sent per second over the last second (every mode). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|State")
	float SentFps = 0.0f;

	//~ Detection display (synced / real time / real time + motion compensation) -------

	/**
	 * Age of the mask on screen: world time now - the capture world time of the frame it came
	 * from, ms (the HUD's "mask NNN ms old"). Grows until the next mask replaces it.
	 */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	float MaskAgeMs = 0.0f;

	/** Name the server gave in SERVER_INFO ("PC GPU", "KV260 DPU", ...); empty if it did not say. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	FString ServerName;

	/** "pc" or "board" (SERVER_INFO), empty if unknown. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	FString ServerKind;

	/** The server's counts for this connection (FRAME_INFO): received, inferred, skipped. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	int32 SrvFramesRx = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	int32 SrvFramesDone = 0;
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	int32 SrvFramesSkipped = 0;

	/** Frame id shown on screen A (CameraTexture). In synced mode = FrameId once a mask is in. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Detection display")
	int32 CameraFrameId = 0;

	/** The colour render target the perception SceneCapture writes into. */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Live Seg|State")
	TObjectPtr<UTextureRenderTarget2D> CaptureRT = nullptr;

	/** The class mask returned by the server, ready to draw. */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Live Seg|State")
	TObjectPtr<UTexture2D> SegTexture = nullptr;

	//~ Map state ------------------------------------------------------------

	/** Latest MAP_METRICS from the server. `bValid` is false until the first one arrives. */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Map")
	FAUVMapMetrics MapMetrics;

	/**
	 * North-up minimap rebuilt from the server's MINIMAP_PNG. Alpha is 0 on unsurveyed reef,
	 * so it composites over the HUD plate AND over the world as a health decal.
	 * Row 0 = largest world X, column 0 = smallest world Y.
	 */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Live Seg|Map")
	TObjectPtr<UTexture2D> MinimapTexture = nullptr;

	/**
	 * Screen A, BGRA sRGB (see bWantCameraTexture): in the synced display the frame the current
	 * mask came from (image and mask line up); in the real-time displays the newest capture.
	 */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Live Seg|State")
	TObjectPtr<UTexture2D> CameraTexture = nullptr;

	/**
	 * Real time + motion compensated: the newest mask reprojected from its capture pose to the
	 * pose of the frame on screen A (homography of the horizontal reef plane at the measured
	 * reef height). Alpha 0 where the reprojection has no mask pixel.
	 */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Live Seg|Detection display")
	TObjectPtr<UTexture2D> CompensatedTexture = nullptr;

	/** Bumped every time MinimapTexture is refreshed (so the overlay knows to re-push it). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Map")
	int32 MinimapSerial = 0;

	/** True while the connection is actually running CSG2 (false once v1 fall-back fires). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Map")
	bool bProtocolV2Active = false;

	/** Last ERROR block text from the server (e.g. "health map disabled"). */
	UPROPERTY(BlueprintReadOnly, Category = "Live Seg|Map")
	FString LastServerError;

	//~ Wiring --------------------------------------------------------------

	/** Called by AAUVPawn once its components exist. */
	UFUNCTION(BlueprintCallable, Category = "Live Seg")
	void SetCaptureSource(USceneCaptureComponent2D* InCapture, UCameraComponent* InCamera);

	/**
	 * Change the capture / network resolution while running (rebuilds the render target
	 * and the mask texture; the socket and the worker thread are left alone).
	 * The server must have this shape pre-warmed - see live_seg_server.py --warmup-res.
	 */
	UFUNCTION(BlueprintCallable, Category = "Live Seg")
	void SetCaptureResolution(int32 NewWidth, int32 NewHeight);

	UFUNCTION(BlueprintPure, Category = "Live Seg")
	UTextureRenderTarget2D* GetCaptureRT() const { return CaptureRT; }

	UFUNCTION(BlueprintPure, Category = "Live Seg")
	UTexture2D* GetSegTexture() const { return SegTexture; }

	/** True once at least one mask has been received since play began. */
	UFUNCTION(BlueprintPure, Category = "Live Seg")
	bool HasMask() const { return bHasMask; }

	UFUNCTION(BlueprintPure, Category = "Live Seg|Map")
	UTexture2D* GetMinimapTexture() const { return MinimapTexture; }

	/** The last captured frame as an sRGB texture (only while bWantCameraTexture), or null. */
	UFUNCTION(BlueprintPure, Category = "Live Seg")
	UTexture2D* GetCameraTexture() const { return CameraTexture; }

	/** TCP connection to the detection server is up (whether or not anything was sent yet). */
	bool IsServerConnected() const;

	/** True once at least one minimap has been decoded. */
	UFUNCTION(BlueprintPure, Category = "Live Seg|Map")
	bool HasMinimap() const { return MinimapTexture != nullptr && MinimapSerial > 0; }

	/**
	 * Switch the detection display while running. Builds a new network client (a fresh
	 * connection), so no reply of the previous mode can arrive afterwards; a pending map
	 * reset is carried over. Ignored in send-only mode.
	 */
	void SetDetectMode(ERWDetectMode NewMode);
	ERWDetectMode GetDetectMode() const { return DetectMode; }
	/** True when the display is one of the real-time (streaming) modes. */
	bool IsRealtimeDisplay() const { return !bSendOnly && DetectMode != ERWDetectMode::Synced; }
	/** Streaming connection state for the HUD: "" (synced), "streaming", "probing", ... */
	FString StreamStateText() const;
	/** "PC GPU @ 127.0.0.1" / "KV260 DPU @ 192.168.1.10" / "server @ host:port" (unidentified). */
	FString SourceLabel() const;
	/** The compensated mask is current for what screen A shows. */
	bool HasCompensatedMask() const { return CompensatedTexture != nullptr && bCompensatedValid; }

	/**
	 * "Mask classes" (4 health | 7 native): stamped on every following capture as
	 * WANT_NATIVE_CLASSES, so it takes effect on the next request without a reconnect. The
	 * legend follows what the server actually answers (a server that ignores the bit stays at 4).
	 */
	void SetMaskClasses(int32 N);
	/** What is being asked for (4 or 7). */
	int32 GetRequestedMaskClasses() const { return RequestedMaskClasses; }
	/** Classes in the mask on screen now (4, or the server's native count). */
	int32 GetShownMaskClasses() const { return MaskClassNames.Num(); }
	/** Distinct colours in the newest mask (sampled every 4th pixel, capped at 64): AUVPERF. */
	int32 CountMaskColours() const;
	/** The built-in class tables: 4 health (PROTOCOL.md palette) or the 7 native label colours. */
	static void BuiltinClassTable(bool bNative, TArray<FString>& OutNames, TArray<FLinearColor>& OutColors);

	/** AUVPERF window: masks' age at arrival (mean/min/max, count) and the mean age on screen. */
	void TakeDetectWindow(float& OutLagMean, float& OutLagMin, float& OutLagMax, int32& OutLagN,
		float& OutAgeShownMean);

	/** N key: clear the server-side map (RESET_MAP rides on the next request). */
	UFUNCTION(BlueprintCallable, Category = "Live Seg|Map")
	void ResetMap();

	/** Ask for a minimap on the next capture regardless of MinimapHz. */
	UFUNCTION(BlueprintCallable, Category = "Live Seg|Map")
	void RequestMinimapNow() { bForceMinimapRequest = true; }

	//~ Checkpoint videos (UCheckpointVideoComponent) -------------------------------------

	/**
	 * A checkpoint clip takes the camera's place: captures stop, frames still in a GPU readback
	 * are dropped (request ids stay increasing on the wire), and screen A's frame ring is
	 * cleared so it only ever pairs a clip mask with a clip frame.
	 */
	void BeginClipMode();
	/**
	 * One clip frame (BGRA, top-left origin, W x H): sent through the same network client as a
	 * camera frame - same mode, WANT_NATIVE_CLASSES as the "Mask classes" setting - but with no
	 * pose and never RESET_MAP, so the server infers it and folds nothing into the health map.
	 * Also becomes screen A's frame. Returns the request's frame id (0 if nothing was sent).
	 * bForceNativeClasses: WANT_NATIVE_CLASSES on this request whatever the setting (a labelled
	 * frame the checkpoint scores in 7 classes).
	 */
	uint32 SubmitClipFrame(TArray64<uint8>&& BGRA, int32 W, int32 H, bool bForceNativeClasses = false);
	/** Live capture resumes on the next tick. */
	void EndClipMode();
	bool IsClipMode() const { return bClipMode; }
	/** The newest mask on screen came from a frame of the current clip. */
	bool HasClipMask() const;
	/** Called on the game thread for every reply to a frame of the current / last clip. */
	TFunction<void(const FSegResultFrame&)> OnClipResult;
	/** Frame ids of the current / last clip, [ClipFirstId, ClipLastId]; 0 before the first frame. */
	uint32 ClipFirstId = 0;
	uint32 ClipLastId = 0;

	//~ Board navigation (board/docs/NAVIGATION.md) --------------------------------------

	/**
	 * Board-driven survey: every following request carries NAV_DRIVE (bit 6) and NAV_DONE
	 * (bits 16..23), so the board answers with NAV_COMMAND (block 10). Set by AAUVPawn; stamped
	 * per capture, so it survives a detection-display switch. Never sent in send-only.
	 */
	bool bBoardNavDrive = false;
	/** The server's SERVER_INFO said "nav": true (it can drive the AUV). */
	bool bServerCanNav = false;
	/** The seq of the last board command the pawn finished (its low 8 bits go out as NAV_DONE; 0 = none). */
	void SetNavDoneSeq(int32 Seq);
	int32 GetNavDoneSeq() const { return NavDoneSeq; }
	/** The newest NAV_COMMAND the server sent (bValid false before the first). */
	const FBoardNavCommand& GetLatestNavCommand() const { return LatestNavCommand; }
	/** Bumped every time a SERVER_INFO is parsed (a new connection answered). */
	int32 GetServerInfoSerial() const { return ServerTablesSerial; }

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

public:
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

private:
	void CreateResources();
	void ReleaseResources();
	void DoCapture();
	void PumpResults();
	/** Send-only replacement for PumpResults: bOnline = connected, FramesSent, SentFps. */
	void UpdateSendOnlyState();
	/** -sendonly / -segserver= / -segport= / -detectmode= (read once in BeginPlay). */
	void ApplyCommandLine();
	/** A network client for the current mode (not started). */
	TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> MakeNetClient() const;
	/** SERVER_INFO JSON -> ServerName / ServerKind / the server's class tables / bServerCanNav. */
	void ParseServerInfo(const FString& Json);
	/** NAV_COMMAND JSON -> LatestNavCommand (a malformed one is logged and ignored). */
	void ParseNavCommand(const FString& Json);
	FBoardNavCommand LatestNavCommand;
	FString LastNavJson;
	int32 NavDoneSeq = 0;
	/** MaskClassFrac / Names / Colors from one result (native if it carried CLASS_FRAC_NATIVE). */
	void UpdateMaskClasses(const FSegResultFrame& R);

	/** "Mask classes" asked for (4 | 7): settings, -maskclasses=, RWMaskClasses. */
	int32 RequestedMaskClasses = 4;
	/** Class tables the server sent in SERVER_INFO (empty: built-in). */
	TArray<FString> ServerHealthNames;
	TArray<FLinearColor> ServerHealthColors;
	TArray<FString> ServerNativeNames;
	TArray<FLinearColor> ServerNativeColors;
	/** Bumped when SERVER_INFO changes the tables, so the legend is rebuilt. */
	int32 ServerTablesSerial = 0;
	int32 MaskTablesSerial = -1;
	bool bMaskTablesNative = false;
	/** Logged once per request state: asked for 7, the server answered health. */
	bool bWarnedNativeIgnored = false;
	int32 HealthRepliesWhileNative = 0;
	/** Reproject LatestMask to the pose of the frame on screen A (motion compensation). */
	void UpdateCompensatedMask();
	/** Reef height under the capture camera, world Z cm (trace, else the map's mean, else fallback). */
	float MeasureReefZ() const;
	/** MAP_METRICS JSON -> MapMetrics. Returns false if the JSON did not parse. */
	bool ParseMapMetrics(const FString& Json);
	/** Newest readback frame -> CameraTexture (game thread), when screen A wants it. */
	void UpdateCameraTexture();
	uint32 LastDisplaySerial = 0;
	/** PNG bytes -> MinimapTexture (game thread; uses IImageWrapper). */
	void UpdateMinimapTexture(const TArray<uint8>& PNG);
	/**
	 * One-shot: print SegCapture's forward/right/up, its location/rotation and the world ray
	 * through pixel (320,180) so scripts/healthmap/check_basis.py can compare Unreal's
	 * FRotationMatrix against engine.rotator_basis. See STAGE_B1 section 8.4.
	 */
	void LogCaptureBasis();

	UPROPERTY(Transient)
	TObjectPtr<USceneCaptureComponent2D> SegCapture = nullptr;

	UPROPERTY(Transient)
	TObjectPtr<UCameraComponent> SourceCamera = nullptr;

	TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> NetClient;
	TSharedPtr<FSegReadbackPool, ESPMode::ThreadSafe> ReadbackPool;

	float CaptureAccumulator = 0.0f;
	uint32 NextFrameId = 1;
	double LastResultTime = 0.0;
	double LastMaskCaptureTime = 0.0;
	bool bHasMask = false;
	bool bResourcesReady = false;
	bool bLoggedOffline = false;

	/** A checkpoint clip has the camera's place (BeginClipMode .. EndClipMode). */
	bool bClipMode = false;

	/** RESET_MAP is sticky until it has actually been put on the wire. */
	bool bPendingResetMap = false;
	bool bForceMinimapRequest = false;
	double LastMinimapRequestTime = 0.0;
	bool bLoggedBasis = false;
	bool bLoggedServerError = false;

	int32 SentAtRateStart = 0;
	double SentRateStart = 0.0;
	/** Requests sent by clients this component has replaced (FramesSent keeps counting up). */
	int32 SentByOldClients = 0;

	ERWDetectMode DetectMode = ERWDetectMode::Synced;
	/** The newest mask (pixels, capture stamp): screen A pairing and motion compensation. */
	TSharedPtr<FSegResultFrame, ESPMode::ThreadSafe> LatestMask;
	/** Capture stamp of the frame on screen A. */
	FVector CameraLoc = FVector::ZeroVector;
	FRotator CameraRot = FRotator::ZeroRotator;
	float CameraFov = 78.0f;
	int32 CameraW = 0;
	int32 CameraH = 0;
	bool bCompensatedValid = false;
	uint32 CompMaskId = 0;
	int32 CompCameraId = -1;
	/** AUVPERF accumulators (TakeDetectWindow). */
	double LagSumMs = 0.0;
	float LagMinMs = 0.0f;
	float LagMaxMs = 0.0f;
	int32 LagN = 0;
	double AgeShownSumMs = 0.0;
	int32 AgeShownN = 0;

};
