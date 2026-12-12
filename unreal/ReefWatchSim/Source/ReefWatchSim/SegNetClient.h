// ReefWatchSim.
//
// FSegNetClient - worker thread that owns a TCP FSocket to the detection server
// (ReefWatchSim/runtime, or the Kria KV260 board program) and speaks the protocol documented in
// docs/PROTOCOL.md: "CSG2" (v2, default) or "CSEG" (v1).
//
// v2 adds the SegCapture pose to the request and a TLV response carrying the running
// 2.5D health map's metrics and a throttled minimap PNG.  If the server never answers a
// CSG2 request (an old server drops the connection on the unknown magic) and
// bFallbackToV1 is set, the client permanently downgrades to v1 and the demo keeps
// working with no map.
//
// Three link modes (fixed for the life of one client; ULiveSegComponent builds a new client
// when the player changes the Detection display, which also resets every in-flight state):
//
//   * Synced (default): one request in flight. The worker sends the newest frame, waits for
//     its response (OfflineTimeoutSeconds deadline), then sends the next newest frame.
//   * Streaming (SetStreaming, "Real time" detection display): requests carry STREAM_REPLIES
//     and go out at camera rate; the worker never waits for a response. A second thread
//     (FSegStreamReader) reads responses concurrently and publishes them as they arrive; the
//     server answers only the frames it processed (newest wins) and tags each with FRAME_INFO.
//     The first request of a connection is a probe: its response tells whether the server
//     honours streaming (FRAME_INFO with STREAMED). An old server that answers every request
//     is then paced one request in flight (legacy pacing) instead of being flooded. The 2 s
//     per-request deadline does not apply; a connection that answers nothing for
//     StreamLivenessSeconds while requests are outstanding is dropped and reconnected.
//   * Send-only (SetSendOnly, docs/FPGA_INTERFACE.md): the same CSG2 request bytes go out for
//     every newest frame, but no response is awaited or read. No v1 fall-back.
//
// Threading contract:
//   * SubmitFrame()   - called from the RENDER thread (from the GPU readback poll).
//                       Overwrites any not-yet-sent frame, so only the newest frame
//                       is ever sent next (drop the rest).
//   * DequeueResult() - called from the GAME thread.
//   * Everything else lives on the worker thread (and, when streaming, the reader thread).

#pragma once

#include "CoreMinimal.h"
#include "HAL/Runnable.h"
#include "HAL/ThreadSafeCounter.h"
#include "HAL/CriticalSection.h"
#include "Containers/Queue.h"
#include "Templates/SharedPointer.h"

#include <atomic>

class FRunnableThread;
class FSocket;
class FEvent;
class FSegStreamReader;

/** One outbound frame (RGB8, top-left origin, row major). */
struct FSegRequestFrame
{
	uint32 FrameId = 0;
	int32 Width = 0;
	int32 Height = 0;
	/** w*h*3 bytes, RGB8. Emptied once a streamed request has been written (the stamp is kept). */
	TArray<uint8> RGB;
	/** FPlatformTime::Seconds() when the frame was captured (for end-to-end latency). */
	double CaptureTime = 0.0;
	/** FPlatformTime::Seconds() when the request was completely written (streaming RTT). */
	double SendTime = 0.0;

	//~ Protocol v2 (CSG2) -------------------------------------------------------------
	// STAMPED IN DoCapture(), in the same tick as CaptureScene(), and carried through the
	// GPU readback slot. The readback lands 1-3 frames later on the render thread, so
	// reading the pose when the frame is finally SENT would skew it by 2-6 cm at 0.3 m/s -
	// and pose error is the dominant health-map error source (STAGE_B1 section 7).

	/** True when CamLocation / CamRotation hold a real SegCapture transform. */
	bool bPoseValid = false;
	/** SegCapture->GetComponentLocation(), world cm - NOT the pawn's location. */
	FVector CamLocation = FVector::ZeroVector;
	/** SegCapture->GetComponentRotation() - NOT the pawn's rotation. */
	FRotator CamRotation = FRotator::ZeroRotator;
	/** SegCapture->FOVAngle at capture time, degrees. */
	float FovHDeg = 78.0f;
	/** GetWorld()->GetTimeSeconds() at capture time. */
	float WorldTimeSeconds = 0.0f;
	/** Reef height under the camera at capture (world Z, cm): the plane motion compensation uses. */
	float ReefZ = 0.0f;
	/** Ask the server to render a minimap for this frame (it also caps the rate). */
	bool bWantMinimap = false;
	/** Clear the server-side map before folding this frame in. */
	bool bResetMap = false;
	/** Active water-look id (FRWWaterPreset::WireId, 0 = unknown), sent in flags bits 8..11. */
	uint8 WaterLook = 0;
	/** "Mask classes: 7": ask for the model's native classes (WANT_NATIVE_CLASSES, bit 5). Per
	 *  request, so the HUD setting switches without a reconnect. Never sent in send-only. */
	bool bWantNativeClasses = false;
	/**
	 * A checkpoint-video frame (UCheckpointVideoComponent), not a camera frame. It has no pose
	 * (bPoseValid false, so the server answers it without folding it into the health map) and
	 * never carries RESET_MAP: a pending sticky reset waits for the next camera frame instead of
	 * being spent - and acknowledged - on a video frame.
	 */
	bool bClipFrame = false;
	/**
	 * Board navigation (board/docs/NAVIGATION.md): NAV_DRIVE (bit 6) = this client flies the
	 * waypoints of the board's NAV_COMMAND; NavDone (bits 16..23) = low 8 bits of the seq of the
	 * last command it finished, 0 = none. Stamped per request like WaterLook; never in send-only.
	 */
	bool bNavDrive = false;
	uint8 NavDone = 0;
};

/** One inbound mask + statistics packet. */
struct FSegResultFrame
{
	uint32 FrameId = 0;
	int32 Width = 0;
	int32 Height = 0;
	float InferMs = 0.0f;
	float TotalMs = 0.0f;
	float ClassFrac[4] = { 0.f, 0.f, 0.f, 0.f };
	float Stats[4] = { 0.f, 0.f, 0.f, 0.f };
	/** w*h*4 bytes already swizzled to B,G,R,A for PF_B8G8R8A8 upload. */
	TArray<uint8> MaskBGRA;
	/** Round trip measured on the client: request written -> response complete. */
	float LatencyMs = 0.0f;
	double CaptureTime = 0.0;

	//~ Protocol v2 (CSG2) -------------------------------------------------------------

	/** True when this result came back over CSG2. */
	bool bV2 = false;
	/** Server-side HealthMap.update() + render time for the frame it last folded in (ms). */
	float MapMs = 0.0f;
	/** MAP_METRICS (block 4) as raw UTF-8 JSON; empty when the server sent none. */
	FString MapMetricsJson;
	/** MINIMAP_PNG (block 5); empty unless the server rendered one this frame. */
	TArray<uint8> MinimapPNG;
	/** ERROR (block 6): a recoverable server-side problem, e.g. the map is disabled. */
	FString ServerError;
	/** The capture stamp of the frame this mask came from (pose, FOV, world time, reef plane). */
	bool bPoseValid = false;
	FVector CamLocation = FVector::ZeroVector;
	FRotator CamRotation = FRotator::ZeroRotator;
	float FovHDeg = 78.0f;
	float CaptureWorldTime = 0.0f;
	float ReefZ = 0.0f;

	//~ FRAME_INFO (block 7) / SERVER_INFO (block 8): servers that know them, on request ---
	bool bHasFrameInfo = false;
	/** Answered under STREAM_REPLIES (the server processed this frame, newest wins). */
	bool bStreamed = false;
	/** Lockstep server: the mask is a later frame's than the request it answers. */
	bool bReused = false;
	float QueueMs = 0.0f;
	float DoneMs = 0.0f;
	int32 SrvFramesRx = 0;
	int32 SrvFramesDone = 0;
	int32 SrvFramesSkipped = 0;
	/** SERVER_INFO JSON (first response of a connection that asked), else empty. */
	FString ServerInfoJson;

	/**
	 * CLASS_FRAC_NATIVE (block 9): the share of each native class, in SERVER_INFO
	 * "native_classes" order. Non-empty only when the server honoured WANT_NATIVE_CLASSES, which
	 * also means MaskBGRA is in the native colours. Empty = the mask is the 4 health colours.
	 */
	TArray<float> NativeClassFrac;

	/** NAV_COMMAND (block 10, board navigation) as raw UTF-8 JSON; empty when the server sent none. */
	FString NavCommandJson;
};

typedef TSharedPtr<FSegRequestFrame, ESPMode::ThreadSafe> FSegRequestPtr;
typedef TSharedPtr<FSegResultFrame, ESPMode::ThreadSafe> FSegResultPtr;

/** What a streaming connection has learnt about the server. */
enum class ESegStreamState : uint8
{
	Off = 0,          // not a streaming client (synced or send-only)
	Probing = 1,      // connected, first request out, waiting to see if the server streams
	Streaming = 2,    // the server answers with FRAME_INFO STREAMED: free-running
	LegacyPacing = 3, // the server answers every request in order: one request in flight
	FellBack = 4      // the server closed on CSG2 twice before answering: synced client from now on
};

class FSegNetClient : public FRunnable
{
	friend class FSegStreamReader;

public:
	FSegNetClient(const FString& InHost, int32 InPort, float InResponseTimeoutSeconds = 2.0f,
		bool bInUseV2 = true, bool bInFallbackToV1 = true);
	virtual ~FSegNetClient();

	/** Spawn the worker thread. */
	void StartWorker();
	/** Signal the worker to exit, wait for it, close the socket. Safe to call twice. */
	void ShutdownWorker();

	// FRunnable
	virtual bool Init() override;
	virtual uint32 Run() override;
	virtual void Stop() override;
	virtual void Exit() override;

	/** RENDER thread: hand the newest frame over. Replaces (drops) any pending unsent frame. */
	void SubmitFrame(const FSegRequestPtr& Frame);

	/** GAME thread: pop one finished result. Returns false when the queue is empty. */
	bool DequeueResult(FSegResultPtr& OutResult);

	/** True while the TCP connection is up. */
	bool IsConnected() const { return ConnectedFlag.GetValue() != 0; }

	/** Frames thrown away because a newer one replaced them before they were sent. */
	int32 GetDroppedFrames() const { return DroppedFrames.GetValue(); }

	/** Total responses successfully decoded. */
	int32 GetResponseCount() const { return ResponseCount.GetValue(); }

	/**
	 * GAME thread: ask the server to clear its map. Sticky - the flag is re-sent on every
	 * outgoing v2 request until a response for a frame that carried it comes back, so the
	 * reset survives a dropped readback slot, a frame replaced in SubmitFrame, a failed
	 * exchange or a reconnect. Pressing N must never be a no-op.
	 */
	void RequestMapReset() { ResetRequests.Increment(); }
	/** A reset was requested and not yet acknowledged (carried over to a replacement client). */
	bool HasPendingMapReset() const { return ResetRequests.GetValue() != ResetAcked.load(); }

	/** True while requests go out as CSG2; false once the v1 fall-back has fired. */
	bool IsUsingV2() const { return V2Active.GetValue() != 0; }

	/** True once the v1 fall-back has fired (the server never answered a CSG2 request). */
	bool HasFallenBackToV1() const { return bUseV2 && V2Active.GetValue() == 0; }

	/** One-way streaming: send requests, never wait for a response. Call before StartWorker(). */
	void SetSendOnly(bool bInSendOnly) { bSendOnly = bInSendOnly; }
	bool IsSendOnly() const { return bSendOnly; }

	/**
	 * "Real time" detection display: STREAM_REPLIES at camera rate, a reader thread for the
	 * responses, a connection-liveness timeout instead of the per-request deadline.
	 * Call before StartWorker().
	 */
	void SetStreaming(bool bInStreaming, float InLivenessSeconds = 5.0f)
	{
		bStreaming = bInStreaming;
		StreamLivenessSeconds = FMath::Max(1.0f, InLivenessSeconds);
	}
	bool IsStreaming() const { return bStreaming; }
	ESegStreamState GetStreamState() const { return static_cast<ESegStreamState>(StreamState.load()); }

	/** Ask for FRAME_INFO / SERVER_INFO (WANT_INFO flag). Not used in send-only. Before StartWorker(). */
	void SetWantInfo(bool bIn) { bWantInfo = bIn; }

	/** Requests completely written to the socket (every mode). */
	int32 GetSentCount() const { return SentCount.GetValue(); }

private:
	bool EnsureConnected();
	void CloseSocket();
	bool SendAll(const uint8* Data, int32 NumBytes);
	bool RecvAll(uint8* Dest, int32 NumBytes, double DeadlineSeconds);
	bool ExchangeFrame(const FSegRequestPtr& Frame);
	bool ExchangeFrameV1(const FSegRequestPtr& Frame);
	bool ExchangeFrameV2(const FSegRequestPtr& Frame);
	/** Send-only: write one CSG2 request, read nothing. */
	bool SendFrameOnly(const FSegRequestPtr& Frame);
	/** Fill SendScratch with the CSG2 request for Frame (header + RGB8); returns its size. */
	int32 BuildRequestV2(const FSegRequestPtr& Frame, uint32 ExtraFlags = 0, bool bSuppressReset = false);
	/** Common tail: decode mask + fractions + stats into a result and publish it. */
	void FinishResult(const FSegResultPtr& Result, const FSegRequestPtr& Frame,
		const uint8* MaskRGBA, const uint8* ClassFrac16, const uint8* Stats16);
	/** Validate a CSG2 response header (false + a once-only log if implausible: drop the link). */
	bool ParseHeaderV2(const uint8* Header, const FSegResultPtr& Result, uint32& OutPayloadLen,
		bool& bLoggedFlag);
	/** Walk the TLV blocks into Result (blocks 1..10). False on a protocol error. */
	bool DecodeBlocksV2(const TArray<uint8>& Payload, const FSegResultPtr& Result,
		const uint8*& OutMask, const uint8*& OutFrac, const uint8*& OutStats, bool& bLoggedFlag);

	//~ streaming ---------------------------------------------------------------------
	/** One worker-loop step of a streaming connection (already connected). */
	void StreamStep();
	bool StreamSendFrame(const FSegRequestPtr& Frame);
	void StartReader();
	/** Stop the reader, close the socket, forget the connection's in-flight state. */
	void TeardownStream(const TCHAR* Why);
	/** Reader thread body. */
	void ReaderLoop();
	bool StreamRecv(uint8* Dest, int32 NumBytes);

	FString Host;
	int32 Port;
	float ResponseTimeoutSeconds;

	/** Configured intent (CSG2 unless the component disabled it). */
	bool bUseV2 = true;
	/** Downgrade to CSEG when a server never answers CSG2. */
	bool bFallbackToV1 = true;
	/** One-way streaming to the board (no responses). */
	bool bSendOnly = false;
	/** STREAM_REPLIES link (Real time detection display). */
	bool bStreaming = false;
	bool bWantInfo = false;
	float StreamLivenessSeconds = 5.0f;
	FThreadSafeCounter SentCount;
	/** Live protocol selection, read by the render thread via IsUsingV2(). */
	FThreadSafeCounter V2Active;
	/**
	 * Consecutive CSG2 exchanges that failed **with the peer closing the socket** before ANY
	 * CSG2 response was ever decoded. A response TIMEOUT does not count: under PIE the first
	 * frame can easily miss a 2 s deadline while the GPU is still uploading 2.4 GB of splats,
	 * and downgrading on that would silently delete the health map for the whole session.
	 */
	int32 V2FailuresBeforeFirstResponse = 0;
	bool bEverGotV2Response = false;
	static constexpr int32 V2FailuresBeforeFallback = 2;
	/** Set by SendAll/RecvAll when the socket itself failed (vs. simply running out of time). */
	bool bPeerClosed = false;
	/** When the v1 downgrade last fired / was last re-probed, so it can be undone. */
	double LastV2RetrySeconds = 0.0;
	static constexpr double V2RetryPeriodSeconds = 10.0;

	/** Sticky RESET_MAP: bumped on the game thread, acknowledged by the worker / reader. */
	FThreadSafeCounter ResetRequests;
	/** The ResetRequests value the server has confirmed folding in. */
	std::atomic<int32> ResetAcked{ 0 };
	/** Worker thread: the ResetRequests value carried by the request currently in flight. */
	int32 ResetInFlight = 0;

	FSocket* Socket = nullptr;
	FRunnableThread* Thread = nullptr;
	FEvent* WakeEvent = nullptr;

	FThreadSafeCounter StopFlag;
	FThreadSafeCounter ConnectedFlag;
	FThreadSafeCounter DroppedFrames;
	FThreadSafeCounter ResponseCount;

	/** Newest submitted-but-unsent frame. */
	FCriticalSection PendingCS;
	FSegRequestPtr PendingFrame;

	TQueue<FSegResultPtr, EQueueMode::Spsc> Results;

	/** Reconnect backoff, 0.5 s doubling to 5 s (PROTOCOL.md). */
	float BackoffSeconds = 0.5f;

	/** One-shot error logging so a dead server does not spam the log every frame. */
	bool bLoggedConnectFailure = false;
	bool bLoggedIoFailure = false;
	bool bLoggedProtocolFailure = false;

	/** Scratch buffer reused for the outbound header + payload. */
	TArray<uint8> SendScratch;

	//~ streaming state (worker + reader; StreamCS guards the non-atomic parts) ----------
	FSegStreamReader* ReaderRunnable = nullptr;
	FRunnableThread* ReaderThread = nullptr;
	FThreadSafeCounter ReaderStop;
	FThreadSafeCounter ReaderFailed;
	std::atomic<uint8> StreamState{ 0 };
	FCriticalSection StreamCS;
	/** Sent requests (pixels dropped) by FrameId % size: the capture stamp a response refers to. */
	static constexpr int32 SentRingSize = 128;
	FSegRequestPtr SentRing[SentRingSize];
	/** Requests written / responses read on this connection (probe + legacy pacing). */
	int32 ConnSent = 0;
	int32 ConnReceived = 0;
	/** First send after the last response (0 = nothing outstanding): the liveness clock. */
	double OldestUnansweredSend = 0.0;
	/** Sticky reset bookkeeping for streaming: the first frame that carried the value. */
	uint32 StreamResetFirstFrame = 0;
	int32 StreamResetValue = 0;
	/** A newer reset is pending behind an acknowledged one: send one request without the bit,
	 *  so a server that counts rising edges sees a new edge. */
	bool bStreamResetGap = false;
	/** Peer closed before any response, twice: fall back to the synced client. */
	int32 StreamClosesBeforeResponse = 0;
	bool bEverStreamResponse = false;
	bool bConnGotResponse = false;
	bool bLoggedReaderProtocol = false;
	bool bLoggedLegacy = false;
};
