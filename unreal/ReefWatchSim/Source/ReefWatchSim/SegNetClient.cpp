// ReefWatchSim.

#include "SegNetClient.h"
#include "ReefWatchSim.h"

#include "HAL/RunnableThread.h"
#include "HAL/PlatformProcess.h"
#include "HAL/Event.h"
#include "Misc/ScopeLock.h"
#include "Sockets.h"
#include "SocketSubsystem.h"
#include "IPAddress.h"

namespace CoralSegProtocol
{
	// x86-64 is little-endian, so a plain FMemory::Memcpy of a native uint32 / float already
	// produces the little-endian bytes the server's csg2.py unpacks with "<" (docs/PROTOCOL.md).
	static const uint8 Magic[4] = { 'C', 'S', 'E', 'G' };
	static const uint8 MagicV2[4] = { 'C', 'S', 'G', '2' };

	/** v1 request: magic[4] + frame_id + width + height + fmt + payload_len */
	static constexpr int32 RequestHeaderBytes = 4 + 5 * 4;
	/** v1 response: magic[4] + frame_id + width + height + infer_ms + total_ms + payload_len */
	static constexpr int32 ResponseHeaderBytes = 4 + 6 * 4;

	/** v2 request: magic + version + frame_id + w + h + fmt + payload_len + flags + 8 floats */
	static constexpr int32 RequestHeaderBytesV2 = 4 + 7 * 4 + 8 * 4;      // 64
	/** v2 response: magic + frame_id + w + h + infer_ms + map_ms + total_ms + payload_len */
	static constexpr int32 ResponseHeaderBytesV2 = 4 + 7 * 4;             // 32
	/** offset of `flags` in the v2 request header */
	static constexpr int32 FlagsOffsetV2 = 28;

	static constexpr uint32 VersionV2 = 2;
	static constexpr uint32 Fmt_RGB8 = 0;

	// Request flags (PROTOCOL.md v2).
	static constexpr uint32 Flag_PoseValid = 1u << 0;
	static constexpr uint32 Flag_WantMinimap = 1u << 1;
	static constexpr uint32 Flag_ResetMap = 1u << 2;
	/** Streaming: the server answers only frames it processed, asynchronously (newest wins). */
	static constexpr uint32 Flag_StreamReplies = 1u << 3;
	/** FRAME_INFO on every response + SERVER_INFO once per connection. */
	static constexpr uint32 Flag_WantInfo = 1u << 4;
	/** Mask in the model's native classes + CLASS_FRAC_NATIVE (servers that support it). */
	static constexpr uint32 Flag_WantNativeClasses = 1u << 5;
	/** Board navigation: this client flies the board's NAV_COMMAND waypoints (board/docs/NAVIGATION.md). */
	static constexpr uint32 Flag_NavDrive = 1u << 6;
	// bits 8..11: water-look id (informational; servers ignore it, recordings keep it)
	static constexpr uint32 WaterLookShift = 8;
	/** bits 16..23: NAV_DONE, low 8 bits of the seq of the last board command finished (0 = none). */
	static constexpr uint32 NavDoneShift = 16;

	// Response TLV block ids.
	static constexpr uint32 Block_MaskRGBA = 1;
	static constexpr uint32 Block_ClassFrac = 2;
	static constexpr uint32 Block_Stats = 3;
	static constexpr uint32 Block_MapMetrics = 4;
	static constexpr uint32 Block_MinimapPNG = 5;
	static constexpr uint32 Block_Error = 6;
	static constexpr uint32 Block_FrameInfo = 7;
	static constexpr uint32 Block_ServerInfo = 8;
	/** count u32 + float32[count]: native class shares (only with WANT_NATIVE_CLASSES). */
	static constexpr uint32 Block_ClassFracNative = 9;
	static constexpr uint32 MaxNativeClasses = 32;
	/** UTF-8 JSON: the board's current navigation command (only with NAV_DRIVE). */
	static constexpr uint32 Block_NavCommand = 10;

	/** FRAME_INFO: frame_id, info_flags, world_time_s, queue_ms, done_ms, rx, done, skipped. */
	static constexpr uint32 FrameInfoBytes = 32;
	static constexpr uint32 Info_Streamed = 1u << 0;
	static constexpr uint32 Info_Reused = 1u << 1;

	/** Refuse to allocate more than this for one response payload. */
	static constexpr uint32 MaxResponsePayload = 128u * 1024u * 1024u;

	FORCEINLINE void WriteU32(uint8*& Cursor, uint32 Value)
	{
		FMemory::Memcpy(Cursor, &Value, 4);
		Cursor += 4;
	}

	FORCEINLINE void WriteF32(uint8*& Cursor, float Value)
	{
		FMemory::Memcpy(Cursor, &Value, 4);
		Cursor += 4;
	}

	FORCEINLINE uint32 ReadU32(const uint8*& Cursor)
	{
		uint32 Value = 0;
		FMemory::Memcpy(&Value, Cursor, 4);
		Cursor += 4;
		return Value;
	}

	FORCEINLINE float ReadF32(const uint8*& Cursor)
	{
		float Value = 0.0f;
		FMemory::Memcpy(&Value, Cursor, 4);
		Cursor += 4;
		return Value;
	}
}

/** The streaming receive thread: reads responses while the worker keeps sending. */
class FSegStreamReader : public FRunnable
{
public:
	explicit FSegStreamReader(FSegNetClient* InClient) : Client(InClient) {}
	virtual uint32 Run() override
	{
		Client->ReaderLoop();
		return 0;
	}

private:
	FSegNetClient* Client;
};

FSegNetClient::FSegNetClient(const FString& InHost, int32 InPort, float InResponseTimeoutSeconds,
	bool bInUseV2, bool bInFallbackToV1)
	: Host(InHost)
	, Port(InPort)
	, ResponseTimeoutSeconds(InResponseTimeoutSeconds)
	, bUseV2(bInUseV2)
	, bFallbackToV1(bInFallbackToV1)
{
	V2Active.Set(bUseV2 ? 1 : 0);
	WakeEvent = FPlatformProcess::GetSynchEventFromPool(false);
}

FSegNetClient::~FSegNetClient()
{
	ShutdownWorker();

	if (WakeEvent)
	{
		FPlatformProcess::ReturnSynchEventToPool(WakeEvent);
		WakeEvent = nullptr;
	}
}

void FSegNetClient::StartWorker()
{
	if (Thread == nullptr)
	{
		StopFlag.Set(0);
		if (bStreaming && !bSendOnly)
		{
			StreamState.store(static_cast<uint8>(ESegStreamState::Probing));
		}
		Thread = FRunnableThread::Create(this, TEXT("CoralSegNetClient"), 0, TPri_BelowNormal);
	}
}

void FSegNetClient::ShutdownWorker()
{
	StopFlag.Set(1);

	if (WakeEvent)
	{
		WakeEvent->Trigger();
	}

	if (Thread)
	{
		Thread->WaitForCompletion();
		delete Thread;
		Thread = nullptr;
	}

	if (ReaderThread)
	{
		TeardownStream(nullptr);          // the worker normally did this on its way out
	}
	CloseSocket();

	{
		FScopeLock Lock(&PendingCS);
		PendingFrame.Reset();
	}

	FSegResultPtr Discard;
	while (Results.Dequeue(Discard))
	{
		// drain
	}
}

bool FSegNetClient::Init()
{
	return true;
}

void FSegNetClient::Stop()
{
	StopFlag.Set(1);
	if (WakeEvent)
	{
		WakeEvent->Trigger();
	}
}

void FSegNetClient::Exit()
{
	if (ReaderThread == nullptr)
	{
		CloseSocket();
	}
}

void FSegNetClient::SubmitFrame(const FSegRequestPtr& Frame)
{
	if (!Frame.IsValid())
	{
		return;
	}

	{
		FScopeLock Lock(&PendingCS);
		if (PendingFrame.IsValid())
		{
			// The worker never caught up with the previous frame: drop it, always send the newest.
			// The PIXELS are disposable; the control bits it was carrying are not, so inherit
			// them - otherwise a dropped frame silently swallows a minimap request (the HUD
			// map then stalls for a whole 1/MinimapHz period) or a map reset.
			if (PendingFrame->bWantMinimap) { Frame->bWantMinimap = true; }
			if (PendingFrame->bResetMap)    { Frame->bResetMap = true; }
			DroppedFrames.Increment();
		}
		PendingFrame = Frame;
	}

	if (WakeEvent)
	{
		WakeEvent->Trigger();
	}
}

bool FSegNetClient::DequeueResult(FSegResultPtr& OutResult)
{
	return Results.Dequeue(OutResult);
}

void FSegNetClient::CloseSocket()
{
	if (Socket)
	{
		Socket->Close();
		if (ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM))
		{
			SocketSubsystem->DestroySocket(Socket);
		}
		Socket = nullptr;
	}
	ConnectedFlag.Set(0);
}

bool FSegNetClient::EnsureConnected()
{
	if (Socket != nullptr && ConnectedFlag.GetValue() != 0)
	{
		return true;
	}

	CloseSocket();

	ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (SocketSubsystem == nullptr)
	{
		return false;
	}

	bool bAddrValid = false;
	TSharedRef<FInternetAddr> Addr = SocketSubsystem->CreateInternetAddr();
	Addr->SetIp(*Host, bAddrValid);
	Addr->SetPort(Port);

	if (!bAddrValid)
	{
		if (!bLoggedConnectFailure)
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("SegNetClient: invalid host address '%s'"), *Host);
			bLoggedConnectFailure = true;
		}
		return false;
	}

	Socket = SocketSubsystem->CreateSocket(NAME_Stream, TEXT("CoralSegClient"), Addr->GetProtocolType());
	if (Socket == nullptr)
	{
		if (!bLoggedConnectFailure)
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("SegNetClient: could not create socket"));
			bLoggedConnectFailure = true;
		}
		return false;
	}

	Socket->SetNonBlocking(false);
	Socket->SetNoDelay(true);
	int32 ActualBufferSize = 0;
	Socket->SetSendBufferSize(4 * 1024 * 1024, ActualBufferSize);
	Socket->SetReceiveBufferSize(4 * 1024 * 1024, ActualBufferSize);

	if (!Socket->Connect(*Addr))
	{
		CloseSocket();
		if (!bLoggedConnectFailure)
		{
			if (bSendOnly)
			{
				UE_LOG(LogCoralAUV, Warning,
					TEXT("SegNetClient: send-only connect to %s:%d failed - is the board receiver running (python3 -m reefwatch_board, board/README.md)? (logged once)"),
					*Host, Port);
			}
			else
			{
				UE_LOG(LogCoralAUV, Warning,
					TEXT("SegNetClient: connect to %s:%d failed - is the detection server running (tools/start_server.bat)? (logged once)"),
					*Host, Port);
			}
			bLoggedConnectFailure = true;
		}
		return false;
	}

	ConnectedFlag.Set(1);
	BackoffSeconds = 0.5f;
	bLoggedConnectFailure = false;
	bLoggedIoFailure = false;
	bLoggedProtocolFailure = false;
	UE_LOG(LogCoralAUV, Log, TEXT("SegNetClient: connected to %s:%d%s"), *Host, Port,
		(bStreaming && !bSendOnly && GetStreamState() != ESegStreamState::FellBack)
			? TEXT(" (streaming: STREAM_REPLIES, async replies)") : TEXT(""));
	return true;
}

bool FSegNetClient::SendAll(const uint8* Data, int32 NumBytes)
{
	// Bounded: a stalled server must never wedge this thread, or PIE shutdown
	// would block forever inside FRunnableThread::WaitForCompletion.
	const double Deadline = FPlatformTime::Seconds() + ResponseTimeoutSeconds;

	int32 Total = 0;
	while (Total < NumBytes)
	{
		if (StopFlag.GetValue() != 0 || Socket == nullptr)
		{
			return false;
		}

		if (!Socket->Wait(ESocketWaitConditions::WaitForWrite, FTimespan::FromMilliseconds(50)))
		{
			if (FPlatformTime::Seconds() > Deadline)
			{
				return false;
			}
			continue;
		}

		int32 Sent = 0;
		if (!Socket->Send(Data + Total, NumBytes - Total, Sent))
		{
			bPeerClosed = true;
			return false;
		}
		if (Sent <= 0)
		{
			if (FPlatformTime::Seconds() > Deadline)
			{
				return false;
			}
			FPlatformProcess::SleepNoStats(0.0005f);
			continue;
		}
		Total += Sent;
	}
	return true;
}

bool FSegNetClient::RecvAll(uint8* Dest, int32 NumBytes, double DeadlineSeconds)
{
	int32 Total = 0;
	while (Total < NumBytes)
	{
		if (StopFlag.GetValue() != 0 || Socket == nullptr)
		{
			return false;
		}

		if (!Socket->Wait(ESocketWaitConditions::WaitForRead, FTimespan::FromMilliseconds(50)))
		{
			if (FPlatformTime::Seconds() > DeadlineSeconds)
			{
				return false;
			}
			continue;
		}

		int32 Read = 0;
		if (!Socket->Recv(Dest + Total, NumBytes - Total, Read))
		{
			bPeerClosed = true;
			return false;
		}
		if (Read <= 0)
		{
			// Peer closed the connection.
			bPeerClosed = true;
			return false;
		}
		Total += Read;
	}
	return true;
}

bool FSegNetClient::ExchangeFrame(const FSegRequestPtr& Frame)
{
	if (V2Active.GetValue() != 0)
	{
		bPeerClosed = false;
		const bool bOk = ExchangeFrameV2(Frame);
		if (!bOk && bFallbackToV1 && !bEverGotV2Response && bPeerClosed)
		{
			// An old (v1-only) server answers a "CSG2" magic by dropping the connection, so
			// the failure mode is indistinguishable from a dead server - except that it
			// repeats forever. Downgrade after a couple of tries and keep the demo alive
			// without the map.
			//
			// Only a CLOSED socket is evidence of that. A response timeout means the server
			// is alive and merely slow, which is exactly what the first PIE frames look like
			// while the GPU is still busy with the splats - downgrading there silently
			// deleted the health map for the rest of the session.
			if (++V2FailuresBeforeFirstResponse >= V2FailuresBeforeFallback)
			{
				V2Active.Set(0);
				LastV2RetrySeconds = FPlatformTime::Seconds();
				UE_LOG(LogCoralAUV, Warning,
					TEXT("SegNetClient: the server closed the connection on CSG2 - falling back to ")
					TEXT("CSEG v1 (no health map). Retrying CSG2 every %.0f s; start a Stage B2 or ")
					TEXT("later detection server (CSG2) to get the map back."),
					V2RetryPeriodSeconds);
			}
		}
		return bOk;
	}

	// Downgraded. Re-probe CSG2 periodically so the fall-back is reversible: the server may
	// have been restarted, or the downgrade may have been provoked by a transient stall.
	if (bUseV2 && bFallbackToV1)
	{
		const double Now = FPlatformTime::Seconds();
		if (Now - LastV2RetrySeconds >= V2RetryPeriodSeconds)
		{
			LastV2RetrySeconds = Now;
			bPeerClosed = false;
			if (ExchangeFrameV2(Frame))
			{
				V2Active.Set(1);
				V2FailuresBeforeFirstResponse = 0;
				UE_LOG(LogCoralAUV, Log,
					TEXT("SegNetClient: CSG2 accepted again - the 2.5D health map is back on."));
				return true;
			}
			if (bPeerClosed)
			{
				// A v1-only server drops the connection on the unknown magic; let the outer
				// loop reconnect and carry on in v1 until the next probe.
				return false;
			}
		}
	}
	return ExchangeFrameV1(Frame);
}

void FSegNetClient::FinishResult(const FSegResultPtr& Result, const FSegRequestPtr& Frame,
	const uint8* MaskRGBA, const uint8* ClassFrac16, const uint8* Stats16)
{
	using namespace CoralSegProtocol;

	const int32 MaskBytes = Result->Width * Result->Height * 4;
	Result->MaskBGRA.SetNumUninitialized(MaskBytes);
	{
		// Protocol delivers RGBA; PF_B8G8R8A8 wants BGRA. Swap R/B in place while copying.
		// NOTE: this is a DISPLAY conversion only. The health map is never fed from these
		// bytes - the server keeps the class ids on its own side precisely so a channel-order
		// slip here could not silently relabel DEGRADED (200,60,40) as OTHER (60,60,200).
		const uint8* Src = MaskRGBA;
		uint8* Dst = Result->MaskBGRA.GetData();
		const int32 NumPixels = MaskBytes / 4;
		for (int32 i = 0; i < NumPixels; ++i)
		{
			Dst[0] = Src[2];
			Dst[1] = Src[1];
			Dst[2] = Src[0];
			Dst[3] = Src[3];
			Src += 4;
			Dst += 4;
		}
	}

	const uint8* FracCursor = ClassFrac16;
	for (int32 i = 0; i < 4; ++i)
	{
		Result->ClassFrac[i] = ReadF32(FracCursor);
	}
	const uint8* StatCursor = Stats16;
	for (int32 i = 0; i < 4; ++i)
	{
		Result->Stats[i] = ReadF32(StatCursor);
	}

	if (Frame.IsValid() && Frame->FrameId != 0)
	{
		// the capture stamp of the request this response refers to
		Result->bPoseValid = Frame->bPoseValid;
		Result->CamLocation = Frame->CamLocation;
		Result->CamRotation = Frame->CamRotation;
		Result->FovHDeg = Frame->FovHDeg;
		Result->CaptureWorldTime = Frame->WorldTimeSeconds;
		Result->ReefZ = Frame->ReefZ;
	}

	ResponseCount.Increment();
	Results.Enqueue(Result);
}

bool FSegNetClient::ExchangeFrameV1(const FSegRequestPtr& Frame)
{
	using namespace CoralSegProtocol;

	const int32 PayloadBytes = Frame->Width * Frame->Height * 3;
	if (Frame->RGB.Num() != PayloadBytes || PayloadBytes <= 0)
	{
		return true; // malformed local frame, but not a socket problem
	}

	SendScratch.SetNumUninitialized(RequestHeaderBytes + PayloadBytes);
	uint8* Cursor = SendScratch.GetData();
	FMemory::Memcpy(Cursor, Magic, 4);
	Cursor += 4;
	WriteU32(Cursor, Frame->FrameId);
	WriteU32(Cursor, static_cast<uint32>(Frame->Width));
	WriteU32(Cursor, static_cast<uint32>(Frame->Height));
	WriteU32(Cursor, Fmt_RGB8);
	WriteU32(Cursor, static_cast<uint32>(PayloadBytes));
	FMemory::Memcpy(Cursor, Frame->RGB.GetData(), PayloadBytes);

	const double SendStart = FPlatformTime::Seconds();

	if (!SendAll(SendScratch.GetData(), RequestHeaderBytes + PayloadBytes))
	{
		return false;
	}
	SentCount.Increment();

	const double Deadline = SendStart + ResponseTimeoutSeconds;

	uint8 Header[ResponseHeaderBytes];
	if (!RecvAll(Header, ResponseHeaderBytes, Deadline))
	{
		return false;
	}

	const uint8* HeaderCursor = Header;
	if (FMemory::Memcmp(HeaderCursor, Magic, 4) != 0)
	{
		if (!bLoggedProtocolFailure)
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("SegNetClient: bad response magic, dropping connection (logged once)"));
			bLoggedProtocolFailure = true;
		}
		return false;
	}
	HeaderCursor += 4;

	const uint32 RespFrameId = ReadU32(HeaderCursor);
	const uint32 RespWidth = ReadU32(HeaderCursor);
	const uint32 RespHeight = ReadU32(HeaderCursor);
	const float InferMs = ReadF32(HeaderCursor);
	const float TotalMs = ReadF32(HeaderCursor);
	const uint32 RespPayloadLen = ReadU32(HeaderCursor);

	const uint32 ExpectedPayload = RespWidth * RespHeight * 4u + 4u * 4u + 4u * 4u;
	if (RespWidth == 0 || RespHeight == 0 || RespWidth > 8192 || RespHeight > 8192 || RespPayloadLen != ExpectedPayload)
	{
		if (!bLoggedProtocolFailure)
		{
			UE_LOG(LogCoralAUV, Warning,
				TEXT("SegNetClient: response payload_len %u does not match %ux%u (expected %u); dropping connection (logged once)"),
				RespPayloadLen, RespWidth, RespHeight, ExpectedPayload);
			bLoggedProtocolFailure = true;
		}
		return false;
	}

	TArray<uint8> Payload;
	Payload.SetNumUninitialized(static_cast<int32>(RespPayloadLen));
	if (!RecvAll(Payload.GetData(), Payload.Num(), Deadline))
	{
		return false;
	}

	const double Now = FPlatformTime::Seconds();

	FSegResultPtr Result = MakeShared<FSegResultFrame, ESPMode::ThreadSafe>();
	Result->FrameId = RespFrameId;
	Result->Width = static_cast<int32>(RespWidth);
	Result->Height = static_cast<int32>(RespHeight);
	Result->InferMs = InferMs;
	Result->TotalMs = TotalMs;
	Result->LatencyMs = static_cast<float>((Now - SendStart) * 1000.0);
	Result->CaptureTime = Frame->CaptureTime;

	const int32 MaskBytes = static_cast<int32>(RespWidth * RespHeight * 4u);
	FinishResult(Result, Frame, Payload.GetData(),
		Payload.GetData() + MaskBytes, Payload.GetData() + MaskBytes + 16);
	return true;
}

int32 FSegNetClient::BuildRequestV2(const FSegRequestPtr& Frame, uint32 ExtraFlags, bool bSuppressReset)
{
	using namespace CoralSegProtocol;

	const int32 PayloadBytes = Frame->Width * Frame->Height * 3;

	// Sticky RESET_MAP. The per-frame flag can be lost three ways - the readback slot pool
	// starves and the stamp is dropped, SubmitFrame replaces a pending frame, or the
	// exchange fails - so N would silently do nothing. The counter is OR'd into every
	// outgoing request until a response for a request that carried it is decoded.
	// A checkpoint-video frame claims nothing: with ResetInFlight = the acknowledged value, its
	// response cannot mark a pending reset as delivered.
	ResetInFlight = Frame->bClipFrame ? ResetAcked.load() : ResetRequests.GetValue();
	const bool bResetSticky = (ResetInFlight != ResetAcked.load());

	uint32 Flags = 0;
	if (Frame->bPoseValid)  { Flags |= Flag_PoseValid; }
	if (Frame->bWantMinimap){ Flags |= Flag_WantMinimap; }
	if ((Frame->bResetMap || bResetSticky) && !bSuppressReset && !Frame->bClipFrame) { Flags |= Flag_ResetMap; }
	Flags |= (static_cast<uint32>(Frame->WaterLook) & 0xFu) << WaterLookShift;
	// WANT_INFO asks for FRAME_INFO / SERVER_INFO (the HUD's source label and timings). Never in
	// send-only: those request bytes stay exactly what the one-way board has always received.
	if (bWantInfo && !bSendOnly) { Flags |= Flag_WantInfo; }
	// "Mask classes: 7" - per request, so it switches without a reconnect; never in send-only
	if (Frame->bWantNativeClasses && !bSendOnly) { Flags |= Flag_WantNativeClasses; }
	// Board navigation: per request; never in send-only (the board cannot steer without replies)
	if (Frame->bNavDrive && !bSendOnly)
	{
		Flags |= Flag_NavDrive | (static_cast<uint32>(Frame->NavDone) << NavDoneShift);
	}
	Flags |= ExtraFlags;

	SendScratch.SetNumUninitialized(RequestHeaderBytesV2 + PayloadBytes);
	uint8* Cursor = SendScratch.GetData();
	FMemory::Memcpy(Cursor, MagicV2, 4);
	Cursor += 4;
	WriteU32(Cursor, VersionV2);
	WriteU32(Cursor, Frame->FrameId);
	WriteU32(Cursor, static_cast<uint32>(Frame->Width));
	WriteU32(Cursor, static_cast<uint32>(Frame->Height));
	WriteU32(Cursor, Fmt_RGB8);
	WriteU32(Cursor, static_cast<uint32>(PayloadBytes));
	WriteU32(Cursor, Flags);
	// The pose is the SEGCAPTURE's world transform, stamped in the same tick as
	// CaptureScene(). FVector is double precision in UE5; the wire is float32 cm, which is
	// ~6 significant digits - millimetre resolution anywhere inside this reef.
	WriteF32(Cursor, static_cast<float>(Frame->CamLocation.X));
	WriteF32(Cursor, static_cast<float>(Frame->CamLocation.Y));
	WriteF32(Cursor, static_cast<float>(Frame->CamLocation.Z));
	WriteF32(Cursor, static_cast<float>(Frame->CamRotation.Pitch));
	WriteF32(Cursor, static_cast<float>(Frame->CamRotation.Yaw));
	WriteF32(Cursor, static_cast<float>(Frame->CamRotation.Roll));
	WriteF32(Cursor, Frame->FovHDeg);
	WriteF32(Cursor, Frame->WorldTimeSeconds);
	FMemory::Memcpy(Cursor, Frame->RGB.GetData(), PayloadBytes);
	return RequestHeaderBytesV2 + PayloadBytes;
}

bool FSegNetClient::SendFrameOnly(const FSegRequestPtr& Frame)
{
	const int32 PayloadBytes = Frame->Width * Frame->Height * 3;
	if (Frame->RGB.Num() != PayloadBytes || PayloadBytes <= 0)
	{
		return true; // malformed local frame, but not a socket problem
	}

	const int32 RequestBytes = BuildRequestV2(Frame);
	if (!SendAll(SendScratch.GetData(), RequestBytes))
	{
		return false;
	}
	// Nothing comes back on this socket. TCP delivers everything written while the connection
	// lives and the board reads every header, so a reset is delivered once it is on the wire.
	ResetAcked.store(ResetInFlight);
	SentCount.Increment();
	return true;
}

bool FSegNetClient::ParseHeaderV2(const uint8* Header, const FSegResultPtr& Result, uint32& OutPayloadLen,
	bool& bLoggedFlag)
{
	using namespace CoralSegProtocol;

	const uint8* HeaderCursor = Header;
	if (FMemory::Memcmp(HeaderCursor, MagicV2, 4) != 0)
	{
		if (!bLoggedFlag)
		{
			UE_LOG(LogCoralAUV, Warning,
				TEXT("SegNetClient: bad CSG2 response magic, dropping connection (logged once)"));
			bLoggedFlag = true;
		}
		return false;
	}
	HeaderCursor += 4;

	const uint32 RespFrameId = ReadU32(HeaderCursor);
	const uint32 RespWidth = ReadU32(HeaderCursor);
	const uint32 RespHeight = ReadU32(HeaderCursor);
	const float InferMs = ReadF32(HeaderCursor);
	const float MapMs = ReadF32(HeaderCursor);
	const float TotalMs = ReadF32(HeaderCursor);
	const uint32 RespPayloadLen = ReadU32(HeaderCursor);

	if (RespWidth == 0 || RespHeight == 0 || RespWidth > 8192 || RespHeight > 8192
		|| RespPayloadLen > MaxResponsePayload
		|| RespPayloadLen < static_cast<uint32>(RespWidth * RespHeight * 4u))
	{
		if (!bLoggedFlag)
		{
			UE_LOG(LogCoralAUV, Warning,
				TEXT("SegNetClient: implausible CSG2 response %ux%u payload_len %u; dropping connection (logged once)"),
				RespWidth, RespHeight, RespPayloadLen);
			bLoggedFlag = true;
		}
		return false;
	}

	Result->FrameId = RespFrameId;
	Result->Width = static_cast<int32>(RespWidth);
	Result->Height = static_cast<int32>(RespHeight);
	Result->InferMs = InferMs;
	Result->TotalMs = TotalMs;
	Result->MapMs = MapMs;
	Result->bV2 = true;
	OutPayloadLen = RespPayloadLen;
	return true;
}

bool FSegNetClient::DecodeBlocksV2(const TArray<uint8>& Payload, const FSegResultPtr& Result,
	const uint8*& OutMask, const uint8*& OutFrac, const uint8*& OutStats, bool& bLoggedFlag)
{
	using namespace CoralSegProtocol;

	OutMask = OutFrac = OutStats = nullptr;
	const uint32 RespPayloadLen = static_cast<uint32>(Payload.Num());
	const uint32 ExpectedMaskBytes = static_cast<uint32>(Result->Width) * static_cast<uint32>(Result->Height) * 4u;
	uint32 Offset = 0;
	while (Offset + 8u <= RespPayloadLen)
	{
		const uint8* BlockCursor = Payload.GetData() + Offset;
		const uint32 BlockId = ReadU32(BlockCursor);
		const uint32 BlockLen = ReadU32(BlockCursor);
		Offset += 8u;
		if (BlockLen > RespPayloadLen - Offset)
		{
			if (!bLoggedFlag)
			{
				UE_LOG(LogCoralAUV, Warning,
					TEXT("SegNetClient: TLV block %u claims %u B but only %u remain; dropping connection (logged once)"),
					BlockId, BlockLen, RespPayloadLen - Offset);
				bLoggedFlag = true;
			}
			return false;
		}

		const uint8* Data = Payload.GetData() + Offset;
		switch (BlockId)
		{
		case Block_MaskRGBA:
			if (BlockLen == ExpectedMaskBytes) { OutMask = Data; }
			break;
		case Block_ClassFrac:
			if (BlockLen == 16) { OutFrac = Data; }
			break;
		case Block_Stats:
			if (BlockLen == 16) { OutStats = Data; }
			break;
		case Block_MapMetrics:
			Result->MapMetricsJson = FString(FUTF8ToTCHAR(reinterpret_cast<const ANSICHAR*>(Data), static_cast<int32>(BlockLen)));
			break;
		case Block_MinimapPNG:
			Result->MinimapPNG.Append(Data, static_cast<int32>(BlockLen));
			break;
		case Block_Error:
			Result->ServerError = FString(FUTF8ToTCHAR(reinterpret_cast<const ANSICHAR*>(Data), static_cast<int32>(BlockLen)));
			break;
		case Block_FrameInfo:
			if (BlockLen >= FrameInfoBytes)     // a longer (future) block: read the known head
			{
				const uint8* C = Data;
				ReadU32(C);                       // frame_id, = the header's
				const uint32 InfoFlags = ReadU32(C);
				Result->CaptureWorldTime = ReadF32(C);
				Result->QueueMs = ReadF32(C);
				Result->DoneMs = ReadF32(C);
				Result->SrvFramesRx = static_cast<int32>(ReadU32(C));
				Result->SrvFramesDone = static_cast<int32>(ReadU32(C));
				Result->SrvFramesSkipped = static_cast<int32>(ReadU32(C));
				Result->bStreamed = (InfoFlags & Info_Streamed) != 0;
				Result->bReused = (InfoFlags & Info_Reused) != 0;
				Result->bHasFrameInfo = true;
			}
			break;
		case Block_ServerInfo:
			Result->ServerInfoJson = FString(FUTF8ToTCHAR(reinterpret_cast<const ANSICHAR*>(Data), static_cast<int32>(BlockLen)));
			break;
		case Block_ClassFracNative:
			if (BlockLen >= 4u)
			{
				const uint8* C = Data;
				const uint32 Count = ReadU32(C);
				// a malformed block is ignored (the mask then reads as health), never fatal
				if (Count >= 1u && Count <= MaxNativeClasses && BlockLen == 4u + 4u * Count)
				{
					Result->NativeClassFrac.SetNumUninitialized(static_cast<int32>(Count));
					for (uint32 i = 0; i < Count; ++i)
					{
						Result->NativeClassFrac[static_cast<int32>(i)] = ReadF32(C);
					}
				}
			}
			break;
		case Block_NavCommand:
			// parsed (and checked) on the game thread; a malformed one is ignored there, never fatal
			Result->NavCommandJson = FString(FUTF8ToTCHAR(reinterpret_cast<const ANSICHAR*>(Data), static_cast<int32>(BlockLen)));
			break;
		default:
			// Unknown block id: skip by length. This is the forward-compatibility rule that
			// lets the server grow new blocks without another version bump.
			break;
		}
		Offset += BlockLen;
	}

	if (OutMask == nullptr || OutFrac == nullptr || OutStats == nullptr)
	{
		if (!bLoggedFlag)
		{
			UE_LOG(LogCoralAUV, Warning,
				TEXT("SegNetClient: CSG2 response missing MASK_RGBA/CLASS_FRAC/STATS; dropping connection (logged once)"));
			bLoggedFlag = true;
		}
		return false;
	}
	return true;
}

bool FSegNetClient::ExchangeFrameV2(const FSegRequestPtr& Frame)
{
	using namespace CoralSegProtocol;

	const int32 PayloadBytes = Frame->Width * Frame->Height * 3;
	if (Frame->RGB.Num() != PayloadBytes || PayloadBytes <= 0)
	{
		return true; // malformed local frame, but not a socket problem
	}

	const int32 RequestBytes = BuildRequestV2(Frame);
	const double SendStart = FPlatformTime::Seconds();
	if (!SendAll(SendScratch.GetData(), RequestBytes))
	{
		return false;
	}
	SentCount.Increment();

	const double Deadline = SendStart + ResponseTimeoutSeconds;

	uint8 Header[ResponseHeaderBytesV2];
	if (!RecvAll(Header, ResponseHeaderBytesV2, Deadline))
	{
		return false;
	}

	FSegResultPtr Result = MakeShared<FSegResultFrame, ESPMode::ThreadSafe>();
	uint32 RespPayloadLen = 0;
	if (!ParseHeaderV2(Header, Result, RespPayloadLen, bLoggedProtocolFailure))
	{
		return false;
	}

	TArray<uint8> Payload;
	Payload.SetNumUninitialized(static_cast<int32>(RespPayloadLen));
	if (!RecvAll(Payload.GetData(), Payload.Num(), Deadline))
	{
		return false;
	}

	const double Now = FPlatformTime::Seconds();

	const uint8* MaskPtr = nullptr;
	const uint8* FracPtr = nullptr;
	const uint8* StatsPtr = nullptr;
	if (!DecodeBlocksV2(Payload, Result, MaskPtr, FracPtr, StatsPtr, bLoggedProtocolFailure))
	{
		return false;
	}

	Result->LatencyMs = static_cast<float>((Now - SendStart) * 1000.0);
	Result->CaptureTime = Frame->CaptureTime;

	FinishResult(Result, Frame, MaskPtr, FracPtr, StatsPtr);

	bEverGotV2Response = true;
	V2FailuresBeforeFirstResponse = 0;
	// The server folded this request in (the map update is deferred but guaranteed), so the
	// reset it carried is now delivered. Anything requested since stays pending.
	ResetAcked.store(ResetInFlight);
	return true;
}

// =========================================================================== streaming
void FSegNetClient::StartReader()
{
	{
		FScopeLock Lock(&StreamCS);
		for (int32 i = 0; i < SentRingSize; ++i)
		{
			SentRing[i].Reset();
		}
		ConnSent = ConnReceived = 0;
		OldestUnansweredSend = 0.0;
		StreamResetFirstFrame = 0;
		bStreamResetGap = false;
	}
	bConnGotResponse = false;
	bPeerClosed = false;
	ReaderStop.Set(0);
	ReaderFailed.Set(0);
	StreamState.store(static_cast<uint8>(ESegStreamState::Probing));
	ReaderRunnable = new FSegStreamReader(this);
	ReaderThread = FRunnableThread::Create(ReaderRunnable, TEXT("CoralSegStreamReader"), 0, TPri_BelowNormal);
}

void FSegNetClient::TeardownStream(const TCHAR* Why)
{
	ReaderStop.Set(1);
	if (ReaderThread)
	{
		ReaderThread->WaitForCompletion();      // its socket waits are 50 ms slices
		delete ReaderThread;
		ReaderThread = nullptr;
	}
	if (ReaderRunnable)
	{
		delete ReaderRunnable;
		ReaderRunnable = nullptr;
	}
	const bool bClosedBeforeResponse = !bConnGotResponse && bPeerClosed;
	CloseSocket();
	{
		FScopeLock Lock(&StreamCS);
		for (int32 i = 0; i < SentRingSize; ++i)
		{
			SentRing[i].Reset();
		}
		ConnSent = ConnReceived = 0;
		OldestUnansweredSend = 0.0;
		StreamResetFirstFrame = 0;
		bStreamResetGap = false;
	}
	ReaderFailed.Set(0);
	if (Why != nullptr && !bLoggedIoFailure)
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("SegNetClient: streaming connection dropped (%s) - reconnecting (logged once)"), Why);
		bLoggedIoFailure = true;
	}
	if (Why != nullptr && bClosedBeforeResponse && !bEverStreamResponse
		&& ++StreamClosesBeforeResponse >= V2FailuresBeforeFallback)
	{
		// e.g. a CSEG-only server: it drops the connection on the CSG2 magic. The synced client
		// has the v1 fall-back, so become that for the rest of this session.
		StreamState.store(static_cast<uint8>(ESegStreamState::FellBack));
		UE_LOG(LogCoralAUV, Warning,
			TEXT("SegNetClient: the server closed the connection twice before answering a streamed request - ")
			TEXT("using the synced client (one request in flight) for this session."));
	}
}

bool FSegNetClient::StreamSendFrame(const FSegRequestPtr& Frame)
{
	using namespace CoralSegProtocol;

	const int32 PayloadBytes = Frame->Width * Frame->Height * 3;
	if (Frame->RGB.Num() != PayloadBytes || PayloadBytes <= 0)
	{
		return true; // malformed local frame, but not a socket problem
	}

	bool bSuppressReset = false;
	{
		FScopeLock Lock(&StreamCS);
		bSuppressReset = bStreamResetGap;
		bStreamResetGap = false;
	}
	const int32 RequestBytes = BuildRequestV2(Frame, Flag_StreamReplies, bSuppressReset);
	uint32 SentFlags = 0;
	FMemory::Memcpy(&SentFlags, SendScratch.GetData() + FlagsOffsetV2, 4);

	const double Now = FPlatformTime::Seconds();
	Frame->SendTime = Now;
	{
		// registered BEFORE the send: on localhost a fast server can answer before SendAll returns
		FScopeLock Lock(&StreamCS);
		if ((SentFlags & Flag_ResetMap) && StreamResetFirstFrame == 0)
		{
			StreamResetFirstFrame = Frame->FrameId;
			StreamResetValue = ResetInFlight;
		}
		SentRing[Frame->FrameId % SentRingSize] = Frame;
		++ConnSent;
		if (OldestUnansweredSend <= 0.0)
		{
			OldestUnansweredSend = Now;
		}
	}
	bPeerClosed = false;
	if (!SendAll(SendScratch.GetData(), RequestBytes))
	{
		return false;
	}
	Frame->RGB.Empty();                      // the stamp stays in the ring, the pixels do not
	SentCount.Increment();
	return true;
}

void FSegNetClient::StreamStep()
{
	if (ReaderThread == nullptr)
	{
		StartReader();                        // a fresh connection
	}
	if (ReaderFailed.GetValue() != 0)
	{
		TeardownStream(TEXT("the server closed the connection or sent a bad response"));
		return;
	}

	const double Now = FPlatformTime::Seconds();
	bool bMaySend = false;
	double Oldest = 0.0;
	{
		FScopeLock Lock(&StreamCS);
		Oldest = OldestUnansweredSend;
		const ESegStreamState St = GetStreamState();
		// probing (first request of the connection) and legacy pacing: one request in flight
		bMaySend = (St == ESegStreamState::Streaming) || (ConnSent == ConnReceived);
	}
	if (Oldest > 0.0 && Now - Oldest > StreamLivenessSeconds)
	{
		TeardownStream(*FString::Printf(TEXT("no response for %.1f s with requests outstanding"), Now - Oldest));
		return;
	}
	if (!bMaySend)
	{
		if (WakeEvent) { WakeEvent->Wait(FTimespan::FromMilliseconds(5)); }
		return;
	}

	FSegRequestPtr Frame;
	{
		FScopeLock Lock(&PendingCS);
		Frame = PendingFrame;
		PendingFrame.Reset();
	}
	if (!Frame.IsValid())
	{
		if (WakeEvent) { WakeEvent->Wait(FTimespan::FromMilliseconds(20)); }
		else { FPlatformProcess::SleepNoStats(0.005f); }
		return;
	}
	if (!StreamSendFrame(Frame))
	{
		TeardownStream(TEXT("a send failed or stalled past the timeout"));
	}
}

bool FSegNetClient::StreamRecv(uint8* Dest, int32 NumBytes)
{
	int32 Total = 0;
	while (Total < NumBytes)
	{
		if (ReaderStop.GetValue() != 0 || StopFlag.GetValue() != 0 || Socket == nullptr)
		{
			return false;
		}
		if (!Socket->Wait(ESocketWaitConditions::WaitForRead, FTimespan::FromMilliseconds(50)))
		{
			continue;                         // liveness is the worker's job
		}
		int32 Read = 0;
		if (!Socket->Recv(Dest + Total, NumBytes - Total, Read) || Read <= 0)
		{
			bPeerClosed = true;
			return false;
		}
		Total += Read;
	}
	return true;
}

void FSegNetClient::ReaderLoop()
{
	using namespace CoralSegProtocol;

	while (ReaderStop.GetValue() == 0 && StopFlag.GetValue() == 0)
	{
		uint8 Header[ResponseHeaderBytesV2];
		if (!StreamRecv(Header, ResponseHeaderBytesV2))
		{
			break;
		}
		FSegResultPtr Result = MakeShared<FSegResultFrame, ESPMode::ThreadSafe>();
		uint32 PayloadLen = 0;
		if (!ParseHeaderV2(Header, Result, PayloadLen, bLoggedReaderProtocol))
		{
			break;
		}
		TArray<uint8> Payload;
		Payload.SetNumUninitialized(static_cast<int32>(PayloadLen));
		if (!StreamRecv(Payload.GetData(), Payload.Num()))
		{
			break;
		}
		const uint8* MaskPtr = nullptr;
		const uint8* FracPtr = nullptr;
		const uint8* StatsPtr = nullptr;
		if (!DecodeBlocksV2(Payload, Result, MaskPtr, FracPtr, StatsPtr, bLoggedReaderProtocol))
		{
			break;
		}

		const double Now = FPlatformTime::Seconds();
		const uint32 Id = Result->FrameId;
		FSegRequestPtr Meta;
		bool bBecameLegacy = false;
		{
			FScopeLock Lock(&StreamCS);
			Meta = SentRing[Id % SentRingSize];
			if (Meta.IsValid() && Meta->FrameId != Id)
			{
				Meta.Reset();                 // evicted (128 frames ago): no stamp for it
			}
			++ConnReceived;
			// the liveness clock restarts if anything was sent after the frame just answered
			uint32 LastSent = 0;
			for (int32 i = 0; i < SentRingSize; ++i)
			{
				if (SentRing[i].IsValid() && SentRing[i]->FrameId > LastSent)
				{
					LastSent = SentRing[i]->FrameId;
				}
			}
			OldestUnansweredSend = (LastSent > Id) ? Now : 0.0;
			if (GetStreamState() == ESegStreamState::Probing)
			{
				const ESegStreamState Next = Result->bStreamed ? ESegStreamState::Streaming : ESegStreamState::LegacyPacing;
				StreamState.store(static_cast<uint8>(Next));
				bBecameLegacy = (Next == ESegStreamState::LegacyPacing);
			}
			// sticky RESET_MAP: acknowledged by a response to a frame sent with (or after) it
			if (StreamResetFirstFrame != 0 && Id >= StreamResetFirstFrame)
			{
				ResetAcked.store(StreamResetValue);
				StreamResetFirstFrame = 0;
				if (ResetRequests.GetValue() != StreamResetValue)
				{
					bStreamResetGap = true;   // a newer N press: make a fresh rising edge
				}
			}
		}
		if (bBecameLegacy && !bLoggedLegacy)
		{
			UE_LOG(LogCoralAUV, Warning,
				TEXT("SegNetClient: the server answered a streamed request without FRAME_INFO STREAMED - it does not ")
				TEXT("support STREAM_REPLIES; pacing one request in flight (as synced) on this connection."));
			bLoggedLegacy = true;
		}

		if (Meta.IsValid())
		{
			Result->LatencyMs = static_cast<float>((Now - Meta->SendTime) * 1000.0);
			Result->CaptureTime = Meta->CaptureTime;
		}
		bConnGotResponse = true;
		bEverStreamResponse = true;
		bEverGotV2Response = true;
		FinishResult(Result, Meta, MaskPtr, FracPtr, StatsPtr);
		if (WakeEvent)
		{
			WakeEvent->Trigger();             // legacy pacing / probe: the next send may go
		}
	}
	if (ReaderStop.GetValue() == 0)
	{
		ReaderFailed.Set(1);
	}
}

uint32 FSegNetClient::Run()
{
	while (StopFlag.GetValue() == 0)
	{
		if (!EnsureConnected())
		{
			// Reconnect backoff: 0.5 s doubling, capped at 5 s.
			const float Wait = BackoffSeconds;
			BackoffSeconds = FMath::Min(BackoffSeconds * 2.0f, 5.0f);

			double Elapsed = 0.0;
			while (Elapsed < Wait && StopFlag.GetValue() == 0)
			{
				FPlatformProcess::SleepNoStats(0.05f);
				Elapsed += 0.05;
			}
			continue;
		}

		if (bStreaming && !bSendOnly && GetStreamState() != ESegStreamState::FellBack)
		{
			StreamStep();
			continue;
		}

		FSegRequestPtr Frame;
		{
			FScopeLock Lock(&PendingCS);
			Frame = PendingFrame;
			PendingFrame.Reset();
		}

		if (!Frame.IsValid())
		{
			if (WakeEvent)
			{
				WakeEvent->Wait(FTimespan::FromMilliseconds(20));
			}
			else
			{
				FPlatformProcess::SleepNoStats(0.005f);
			}
			continue;
		}

		const bool bOk = bSendOnly ? SendFrameOnly(Frame) : ExchangeFrame(Frame);
		if (!bOk)
		{
			if (!bLoggedIoFailure)
			{
				if (bSendOnly)
				{
					UE_LOG(LogCoralAUV, Warning,
						TEXT("SegNetClient: send-only stream failed (receiver closed, or a send stalled past the timeout) - reconnecting (logged once)"));
				}
				else
				{
					UE_LOG(LogCoralAUV, Warning,
						TEXT("SegNetClient: send/receive failed (server busy, closed, or timed out) - reconnecting (logged once)"));
				}
				bLoggedIoFailure = true;
			}
			CloseSocket();
		}
	}

	if (ReaderThread)
	{
		TeardownStream(nullptr);
	}
	CloseSocket();
	return 0;
}
