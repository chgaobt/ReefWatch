// ReefWatchSim.

#include "LiveSegComponent.h"
#include "ReefWatchWater.h"
#include "ReefWatchSim.h"
#include "SegNetClient.h"

#include "Camera/CameraComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/Texture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "TextureResource.h"
#include "RenderingThread.h"
#include "RenderCommandFence.h"
#include "RHI.h"
#include "RHICommandList.h"
#include "RHIGPUReadback.h"
#include "Rendering/Texture2DResource.h"
#include "Camera/CameraComponent.h"
#include "GameFramework/Actor.h"
#include "Engine/World.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Modules/ModuleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/ScopeLock.h"

#include <atomic>

/**
 * Render-thread-only pool of GPU readbacks.
 *
 * The game thread never touches pixels. Each capture enqueues a copy of the render
 * target into a CPU-visible staging texture; on a later frame the render thread
 * polls the fence, and when the copy has landed it converts BGRA -> RGB8 and hands
 * the buffer to the network worker thread. Three slots are enough to cover the
 * usual 1-2 frame GPU latency without ever calling ReadPixels (which would block
 * the game thread on a full RHI flush).
 */
class FSegReadbackPool
{
public:
	static constexpr int32 NumSlots = 3;

	/**
	 * Everything the game thread knew at the moment CaptureScene() was issued.
	 *
	 * The pose fields are NOT decoration. A readback lands 1-3 frames after the capture, so
	 * the only correct pose for the pixels in this slot is the one SegCapture had when the
	 * capture ran. Reading SegCapture again when the frame is finally handed to the network
	 * thread would be 1-3 frames late: 2-6 cm at the pawn's 0.3-1.2 m/s, and the Stage-B1
	 * sim measured 5 cm / 2 deg of pose error as 13 IoU points (STAGE_B1 section 7).
	 */
	struct FCaptureStamp
	{
		uint32 FrameId = 0;
		int32 Width = 0;
		int32 Height = 0;
		double CaptureTime = 0.0;
		bool bPoseValid = false;
		FVector CamLocation = FVector::ZeroVector;
		FRotator CamRotation = FRotator::ZeroRotator;
		float FovHDeg = 78.0f;
		float WorldTimeSeconds = 0.0f;
		float ReefZ = 0.0f;
		bool bWantMinimap = false;
		bool bResetMap = false;
		uint8 WaterLook = 0;
		bool bWantNativeClasses = false;
		bool bNavDrive = false;
		uint8 NavDone = 0;
	};

	struct FSlot
	{
		TUniquePtr<FRHIGPUTextureReadback> Readback;
		FCaptureStamp Stamp;
		bool bBusy = false;
	};

	FSlot Slots[NumSlots];
	TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> Client;
	FThreadSafeCounter SlotStarved;

	// Screen A: the last NumDisplay captured frames as BGRA with alpha 255 and their capture
	// stamps, for ULiveSegComponent::CameraTexture. A ring, not just the newest frame: the synced
	// detection display shows the frame a mask came from (100-200 ms old by the time the mask is
	// in), the real-time displays the newest one. Filled only while the HUD asks for it; swapped
	// under the lock, copied out on the game thread.
	static constexpr int32 NumDisplay = 8;
	struct FDisplaySlot
	{
		uint32 FrameId = 0;
		int32 W = 0;
		int32 H = 0;
		TArray<uint8> BGRA;
		FVector Loc = FVector::ZeroVector;
		FRotator Rot = FRotator::ZeroRotator;
		float Fov = 78.0f;
	};
	std::atomic<bool> bWantDisplay{ false };
	FCriticalSection DisplayLock;
	FDisplaySlot Display[NumDisplay];
	TArray<uint8> DisplayScratch;
	int32 DisplayNewest = -1;
	uint32 DisplaySerial = 0;

	// Checkpoint videos: camera frames captured before a clip started land here after the clip's
	// first frames were already sent. They are dropped instead of sent, so request ids stay
	// increasing on the wire (streaming servers answer in id order) and screen A never shows a
	// late camera frame in the middle of the clip.
	std::atomic<uint32> DropLiveBelowId{ 0 };

	/** Game thread: a frame that did not come from a readback (a checkpoint clip frame). */
	void PushDisplay(uint32 FrameId, int32 W, int32 H, TArray<uint8>&& BGRA)
	{
		FScopeLock Lock(&DisplayLock);
		const int32 Idx = (DisplayNewest + 1) % NumDisplay;
		FDisplaySlot& D = Display[Idx];
		D.BGRA = MoveTemp(BGRA);
		D.FrameId = FrameId;
		D.W = W;
		D.H = H;
		D.Loc = FVector::ZeroVector;
		D.Rot = FRotator::ZeroRotator;
		D.Fov = 0.0f;
		DisplayNewest = Idx;
		++DisplaySerial;
	}

	void ClearDisplay()
	{
		FScopeLock Lock(&DisplayLock);
		for (FDisplaySlot& D : Display)
		{
			D.FrameId = 0;
			D.W = D.H = 0;
		}
		DisplayNewest = -1;
		++DisplaySerial;
	}

	void Poll_RenderThread()
	{
		// Slot index order is NOT age order, and SubmitFrame keeps whichever frame arrives
		// last, so drain oldest-first: the newest ready frame must be the one left pending.
		int32 Order[NumSlots];
		for (int32 i = 0; i < NumSlots; ++i)
		{
			Order[i] = i;
		}
		for (int32 a = 0; a < NumSlots - 1; ++a)
		{
			for (int32 b = a + 1; b < NumSlots; ++b)
			{
				if (Slots[Order[b]].Stamp.FrameId < Slots[Order[a]].Stamp.FrameId)
				{
					Swap(Order[a], Order[b]);
				}
			}
		}

		for (int32 k = 0; k < NumSlots; ++k)
		{
			FSlot& Slot = Slots[Order[k]];
			if (!Slot.bBusy || !Slot.Readback.IsValid())
			{
				continue;
			}
			if (!Slot.Readback->IsReady())
			{
				continue;
			}

			int32 RowPitchInPixels = 0;
			int32 BufferHeight = 0;
			const uint8* Src = static_cast<const uint8*>(Slot.Readback->Lock(RowPitchInPixels, &BufferHeight));

			const FCaptureStamp& St = Slot.Stamp;
			if (Src != nullptr && Client.IsValid() && St.Width > 0 && St.Height > 0
				&& St.FrameId >= DropLiveBelowId.load(std::memory_order_relaxed))
			{
				FSegRequestPtr Frame = MakeShared<FSegRequestFrame, ESPMode::ThreadSafe>();
				Frame->FrameId = St.FrameId;
				Frame->Width = St.Width;
				Frame->Height = St.Height;
				Frame->CaptureTime = St.CaptureTime;
				// the pose that produced THESE pixels, stamped at CaptureScene() time
				Frame->bPoseValid = St.bPoseValid;
				Frame->CamLocation = St.CamLocation;
				Frame->CamRotation = St.CamRotation;
				Frame->FovHDeg = St.FovHDeg;
				Frame->WorldTimeSeconds = St.WorldTimeSeconds;
				Frame->ReefZ = St.ReefZ;
				Frame->bWantMinimap = St.bWantMinimap;
				Frame->bResetMap = St.bResetMap;
				Frame->WaterLook = St.WaterLook;
				Frame->bWantNativeClasses = St.bWantNativeClasses;
				Frame->bNavDrive = St.bNavDrive;
				Frame->NavDone = St.NavDone;
				Frame->RGB.SetNumUninitialized(St.Width * St.Height * 3);

				const int32 SrcStride = (RowPitchInPixels > 0 ? RowPitchInPixels : St.Width) * 4;
				uint8* Dst = Frame->RGB.GetData();
				const bool bDisplay = bWantDisplay.load(std::memory_order_relaxed);
				uint8* Disp = nullptr;
				if (bDisplay)
				{
					DisplayScratch.SetNumUninitialized(St.Width * St.Height * 4);
					Disp = DisplayScratch.GetData();
				}
				for (int32 y = 0; y < St.Height; ++y)
				{
					const uint8* Row = Src + static_cast<int64>(y) * SrcStride;
					if (Disp != nullptr)
					{
						// screen A copy: the same bytes, BGRA, opaque (the capture alpha is not colour)
						for (int32 x = 0; x < St.Width; ++x)
						{
							Disp[0] = Row[4 * x + 0];
							Disp[1] = Row[4 * x + 1];
							Disp[2] = Row[4 * x + 2];
							Disp[3] = 255;
							Disp += 4;
						}
					}
					for (int32 x = 0; x < St.Width; ++x)
					{
						// Render target is PF_B8G8R8A8; protocol fmt 0 wants RGB8.
						Dst[0] = Row[2];
						Dst[1] = Row[1];
						Dst[2] = Row[0];
						Dst += 3;
						Row += 4;
					}
				}
				if (bDisplay)
				{
					FScopeLock Lock(&DisplayLock);
					const int32 Idx = (DisplayNewest + 1) % NumDisplay;
					FDisplaySlot& D = Display[Idx];
					Swap(D.BGRA, DisplayScratch);       // the scratch inherits the evicted buffer
					D.FrameId = St.FrameId;
					D.W = St.Width;
					D.H = St.Height;
					D.Loc = St.CamLocation;
					D.Rot = St.CamRotation;
					D.Fov = St.FovHDeg;
					DisplayNewest = Idx;
					++DisplaySerial;
				}

				Client->SubmitFrame(Frame);
			}

			Slot.Readback->Unlock();
			Slot.bBusy = false;
		}
	}

	void Enqueue_RenderThread(FRHICommandListImmediate& RHICmdList, FTextureRenderTargetResource* Resource,
		const FCaptureStamp& InStamp)
	{
		if (Resource == nullptr)
		{
			return;
		}

		FRHITexture* SourceTexture = Resource->GetRenderTargetTexture();
		if (SourceTexture == nullptr)
		{
			SourceTexture = Resource->TextureRHI.GetReference();
		}
		if (SourceTexture == nullptr)
		{
			return;
		}

		FSlot* Free = nullptr;
		for (int32 i = 0; i < NumSlots; ++i)
		{
			if (!Slots[i].bBusy)
			{
				Free = &Slots[i];
				break;
			}
		}

		if (Free == nullptr)
		{
			// Every staging texture is still in flight: drop this frame rather than stall.
			SlotStarved.Increment();
			return;
		}

		if (!Free->Readback.IsValid())
		{
			Free->Readback = MakeUnique<FRHIGPUTextureReadback>(TEXT("CoralSegReadback"));
		}

		Free->Stamp = InStamp;
		Free->bBusy = true;

		RHICmdList.Transition(FRHITransitionInfo(SourceTexture, ERHIAccess::Unknown, ERHIAccess::CopySrc));
		Free->Readback->EnqueueCopy(RHICmdList, SourceTexture, FResolveRect());
		RHICmdList.Transition(FRHITransitionInfo(SourceTexture, ERHIAccess::CopySrc, ERHIAccess::SRVMask));
	}

	void Release_RenderThread()
	{
		for (int32 i = 0; i < NumSlots; ++i)
		{
			Slots[i].bBusy = false;
			Slots[i].Readback.Reset();
		}
		Client.Reset();
	}
};

ULiveSegComponent::ULiveSegComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.TickGroup = TG_PostUpdateWork;
	bWantsInitializeComponent = false;

	ClassFrac.SetNumZeroed(4);
	Stats.SetNumZeroed(4);
	BuiltinClassTable(false, MaskClassNames, MaskClassColors);
	MaskClassFrac.SetNumZeroed(4);
}

void ULiveSegComponent::BuiltinClassTable(bool bNative, TArray<FString>& OutNames, TArray<FLinearColor>& OutColors)
{
	// = docs/PROTOCOL.md "Classes and palette" (health) and reefwatch_runtime.model.SEVEN_HEX
	// (native); used when the server's SERVER_INFO did not carry the tables.
	OutNames.Reset();
	OutColors.Reset();
	if (bNative)
	{
		static const TCHAR* Names[7] = { TEXT("BLEACHED"), TEXT("DEAD"), TEXT("ALIVE"), TEXT("ROCK"), TEXT("OCEAN"), TEXT("SAND"), TEXT("OTHER") };
		static const FColor Cols[7] = { FColor(0xf4, 0xec, 0x75), FColor(0xea, 0x79, 0x79), FColor(0x67, 0xd8, 0x8d),
			FColor(0x6b, 0x4f, 0x3a), FColor(0x68, 0xb9, 0xef), FColor(0xf3, 0x84, 0x00), FColor(0xe5, 0x91, 0xd6) };
		for (int32 i = 0; i < 7; ++i)
		{
			OutNames.Add(Names[i]);
			OutColors.Add(FLinearColor(Cols[i]));
		}
		return;
	}
	static const TCHAR* Names[4] = { TEXT("LIVE"), TEXT("BLEACHED"), TEXT("DEGRADED"), TEXT("OTHER") };
	static const FColor Cols[4] = { FColor(0, 200, 80), FColor(255, 255, 255), FColor(200, 60, 40), FColor(60, 60, 200) };
	for (int32 i = 0; i < 4; ++i)
	{
		OutNames.Add(Names[i]);
		OutColors.Add(FLinearColor(Cols[i]));
	}
}

void ULiveSegComponent::SetMaskClasses(int32 N)
{
	N = (N == 7) ? 7 : 4;
	if (N == RequestedMaskClasses)
	{
		return;
	}
	RequestedMaskClasses = N;
	bWarnedNativeIgnored = false;
	HealthRepliesWhileNative = 0;
	UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: mask classes -> %d (%s), from the next request%s"), N,
		FReefWatchSettings::MaskClassesLabel(N), bSendOnly ? TEXT(" (send-only: no masks come back, no effect)") : TEXT(""));
}

void ULiveSegComponent::UpdateMaskClasses(const FSegResultFrame& R)
{
	const bool bNative = R.NativeClassFrac.Num() > 0;
	const int32 N = bNative ? R.NativeClassFrac.Num() : 4;
	if (bNative != bMaskTablesNative || MaskTablesSerial != ServerTablesSerial || MaskClassNames.Num() != N)
	{
		const TArray<FString>& SN = bNative ? ServerNativeNames : ServerHealthNames;
		const TArray<FLinearColor>& SC = bNative ? ServerNativeColors : ServerHealthColors;
		const TCHAR* From = TEXT("server");
		if (SN.Num() == N && SC.Num() == N)
		{
			MaskClassNames = SN;
			MaskClassColors = SC;
		}
		else
		{
			BuiltinClassTable(bNative, MaskClassNames, MaskClassColors);
			From = TEXT("built-in");
			while (MaskClassNames.Num() < N)       // an unknown native count: generic entries
			{
				MaskClassNames.Add(FString::Printf(TEXT("CLASS %d"), MaskClassNames.Num()));
				MaskClassColors.Add(FLinearColor(0.5f, 0.5f, 0.5f, 1.0f));
			}
			MaskClassNames.SetNum(N);
			MaskClassColors.SetNum(N);
		}
		if (bNative != bMaskTablesNative || MaskTablesSerial < 0)
		{
			UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: mask classes now %d (%s, %s table: %s)"), N,
				bNative ? TEXT("native") : TEXT("health"), From, *FString::Join(MaskClassNames, TEXT(" ")));
		}
		bMaskTablesNative = bNative;
		MaskTablesSerial = ServerTablesSerial;
	}
	if (bNative)
	{
		MaskClassFrac = R.NativeClassFrac;
		HealthRepliesWhileNative = 0;
	}
	else
	{
		MaskClassFrac.SetNumZeroed(4);
		for (int32 i = 0; i < 4; ++i)
		{
			MaskClassFrac[i] = R.ClassFrac[i];
		}
		// right after a switch a few replies to requests without the bit are still in flight;
		// a steady run of health replies means the server ignores the bit (an old server)
		if (RequestedMaskClasses == 7 && ++HealthRepliesWhileNative == 10 && !bWarnedNativeIgnored)
		{
			bWarnedNativeIgnored = true;
			UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: asked for 7 mask classes but %s answers in the 4 health classes (it ignores WANT_NATIVE_CLASSES) - showing 4"),
				*SourceLabel());
		}
	}
}

int32 ULiveSegComponent::CountMaskColours() const
{
	if (!LatestMask.IsValid() || LatestMask->MaskBGRA.Num() < 4)
	{
		return 0;
	}
	uint32 Seen[64];
	int32 N = 0;
	const uint32* Px = reinterpret_cast<const uint32*>(LatestMask->MaskBGRA.GetData());
	const int32 Num = LatestMask->MaskBGRA.Num() / 4;
	for (int32 i = 0; i < Num && N < 64; i += 4)
	{
		const uint32 C = Px[i];
		int32 k = 0;
		while (k < N && Seen[k] != C)
		{
			++k;
		}
		if (k == N)
		{
			Seen[N++] = C;
		}
	}
	return N;
}

void ULiveSegComponent::SetCaptureSource(USceneCaptureComponent2D* InCapture, UCameraComponent* InCamera)
{
	SegCapture = InCapture;
	SourceCamera = InCamera;

	if (SegCapture && CaptureRT)
	{
		SegCapture->TextureTarget = CaptureRT;
	}
}

void ULiveSegComponent::SetCaptureResolution(int32 NewWidth, int32 NewHeight)
{
	NewWidth = FMath::Clamp(NewWidth, 32, 4096);
	NewHeight = FMath::Clamp(NewHeight, 32, 4096);
	if (NewWidth == CaptureWidth && NewHeight == CaptureHeight && bResourcesReady)
	{
		return;
	}

	// Let every in-flight readback drain before the render target under it changes size.
	if (ReadbackPool.IsValid())
	{
		TSharedPtr<FSegReadbackPool, ESPMode::ThreadSafe> Pool = ReadbackPool;
		ENQUEUE_RENDER_COMMAND(CoralSegResizeDrain)(
			[Pool](FRHICommandListImmediate&)
			{
				for (int32 i = 0; i < FSegReadbackPool::NumSlots; ++i)
				{
					Pool->Slots[i].bBusy = false;
					Pool->Slots[i].Readback.Reset();
				}
			});
		FlushRenderingCommands();
	}

	if (SegCapture)
	{
		SegCapture->TextureTarget = nullptr;
	}
	CaptureRT = nullptr;
	SegTexture = nullptr;
	bResourcesReady = false;
	bHasMask = false;

	CaptureWidth = NewWidth;
	CaptureHeight = NewHeight;
	CreateResources();

	UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: capture resolution now %dx%d"), CaptureWidth, CaptureHeight);
}

void ULiveSegComponent::BeginPlay()
{
	Super::BeginPlay();

	if (!bSegEnabled)
	{
		return;
	}

	CreateResources();
	ApplyCommandLine();

	NetClient = MakeNetClient();
	ReadbackPool = MakeShared<FSegReadbackPool, ESPMode::ThreadSafe>();
	ReadbackPool->Client = NetClient;
	NetClient->StartWorker();

	LastResultTime = FPlatformTime::Seconds();
	LastMinimapRequestTime = 0.0;
	bProtocolV2Active = bUseProtocolV2 || bSendOnly;
	MapMetrics = FAUVMapMetrics();
	SentAtRateStart = 0;
	SentRateStart = LastResultTime;

	UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: %dx%d @ %.1f Hz -> %s:%d  protocol %s  map %s%s"),
		CaptureWidth, CaptureHeight, CaptureHz, *ServerHost, ServerPort,
		bProtocolV2Active ? TEXT("CSG2 (v2)") : TEXT("CSEG (v1)"),
		bMapEnabled ? TEXT("on") : TEXT("off"),
		bSendOnly ? TEXT("  SEND-ONLY (one-way to the board, no responses)")
			: *FString::Printf(TEXT("  detection display %s"), FReefWatchSettings::DetectModeKey(DetectMode)));
}

TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> ULiveSegComponent::MakeNetClient() const
{
	// Send-only always speaks CSG2: the pose is what the board's health map needs.
	TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> C = MakeShared<FSegNetClient, ESPMode::ThreadSafe>(
		ServerHost, ServerPort, OfflineTimeoutSeconds, bUseProtocolV2 || bSendOnly,
		bFallbackToV1OnError && !bSendOnly);
	C->SetSendOnly(bSendOnly);
	// Real time (+ motion compensated): STREAM_REPLIES, a reader thread, a liveness timeout.
	C->SetStreaming(!bSendOnly && DetectMode != ERWDetectMode::Synced, StreamLivenessSeconds);
	// FRAME_INFO / SERVER_INFO (mask source label, capture time of each mask); never in send-only
	C->SetWantInfo(!bSendOnly);
	return C;
}

void ULiveSegComponent::SetDetectMode(ERWDetectMode NewMode)
{
	if (NewMode == DetectMode)
	{
		return;
	}
	const ERWDetectMode OldMode = DetectMode;
	DetectMode = NewMode;
	// screen A re-picks its frame for the new mode, the compensated mask is rebuilt
	CameraFrameId = 0;
	bCompensatedValid = false;
	CompMaskId = 0;
	CompCameraId = -1;
	if (!NetClient.IsValid() || bSendOnly)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: detection display %s -> %s%s"),
			FReefWatchSettings::DetectModeKey(OldMode), FReefWatchSettings::DetectModeKey(NewMode),
			bSendOnly ? TEXT(" (send-only: no masks come back, the display has no effect)") : TEXT(""));
		return;
	}
	const bool bStream = (NewMode != ERWDetectMode::Synced);
	if (NetClient->IsStreaming() == bStream)
	{
		// real time <-> real time + motion compensated: same link, only the drawing changes
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: detection display %s -> %s (same streaming link)"),
			FReefWatchSettings::DetectModeKey(OldMode), FReefWatchSettings::DetectModeKey(NewMode));
		return;
	}

	// A new client = a new connection: no reply of the old mode can arrive after this, and the
	// server starts the new mode with clean per-connection state. The sticky reset survives.
	const bool bCarryReset = NetClient->HasPendingMapReset();
	TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> Old = NetClient;
	NetClient = MakeNetClient();
	if (bCarryReset)
	{
		NetClient->RequestMapReset();
	}
	if (ReadbackPool.IsValid())
	{
		TSharedPtr<FSegReadbackPool, ESPMode::ThreadSafe> Pool = ReadbackPool;
		TSharedPtr<FSegNetClient, ESPMode::ThreadSafe> New = NetClient;
		ENQUEUE_RENDER_COMMAND(CoralSegSwapClient)(
			[Pool, New](FRHICommandListImmediate&)
			{
				Pool->Client = New;            // the old client dies here, on its last reference
			});
	}
	Old->ShutdownWorker();                     // joins its threads (their waits are 50 ms slices)
	SentByOldClients += Old->GetSentCount();
	NetClient->StartWorker();
	SrvFramesRx = SrvFramesDone = SrvFramesSkipped = 0;
	LastResultTime = FPlatformTime::Seconds();  // no OFFLINE flash while the new link comes up
	UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: detection display %s -> %s - new %s connection to %s:%d%s"),
		FReefWatchSettings::DetectModeKey(OldMode), FReefWatchSettings::DetectModeKey(NewMode),
		bStream ? TEXT("streaming (STREAM_REPLIES)") : TEXT("synced (one request in flight)"),
		*ServerHost, ServerPort, bCarryReset ? TEXT(", pending map reset carried over") : TEXT(""));
}

FString ULiveSegComponent::StreamStateText() const
{
	if (!NetClient.IsValid() || bSendOnly)
	{
		return FString();
	}
	switch (NetClient->GetStreamState())
	{
	case ESegStreamState::Probing: return TEXT("connecting");
	case ESegStreamState::Streaming: return TEXT("streaming");
	case ESegStreamState::LegacyPacing: return TEXT("server does not stream - one request in flight");
	case ESegStreamState::FellBack: return TEXT("server does not stream - synced client");
	default: return FString();
	}
}

FString ULiveSegComponent::SourceLabel() const
{
	if (!ServerName.IsEmpty())
	{
		return FString::Printf(TEXT("%s @ %s"), *ServerName, *ServerHost);
	}
	return FString::Printf(TEXT("server @ %s:%d"), *ServerHost, ServerPort);
}

void ULiveSegComponent::ParseServerInfo(const FString& Json)
{
	TSharedPtr<FJsonObject> Root;
	TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Json);
	if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: SERVER_INFO is not JSON (%d chars)"), Json.Len());
		return;
	}
	FString Name, Kind;
	Root->TryGetStringField(TEXT("name"), Name);
	Root->TryGetStringField(TEXT("kind"), Kind);
	if (Name != ServerName || Kind != ServerKind)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: masks come from '%s' (%s) at %s:%d  SERVER_INFO %s"),
			*Name, *Kind, *ServerHost, ServerPort, *Json);
	}
	ServerName = Name;
	ServerKind = Kind;
	// board navigation (board/docs/NAVIGATION.md): only a server that says so can drive the AUV
	bool bNav = false;
	Root->TryGetBoolField(TEXT("nav"), bNav);
	if (bNav != bServerCanNav)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: '%s' %s board navigation"), *Name, bNav ? TEXT("offers") : TEXT("does not offer"));
	}
	bServerCanNav = bNav;

	// class tables for the HUD legend: {"names": [...], "colors": ["#rrggbb", ...]}
	auto ReadTable = [&Root](const TCHAR* Key, TArray<FString>& OutNames, TArray<FLinearColor>& OutColors)
	{
		OutNames.Reset();
		OutColors.Reset();
		const TSharedPtr<FJsonObject>* T = nullptr;
		const TArray<TSharedPtr<FJsonValue>>* Names = nullptr;
		const TArray<TSharedPtr<FJsonValue>>* Cols = nullptr;
		if (!Root->TryGetObjectField(Key, T) || T == nullptr || !(*T)->TryGetArrayField(TEXT("names"), Names)
			|| !(*T)->TryGetArrayField(TEXT("colors"), Cols) || Names->Num() != Cols->Num() || Names->Num() == 0)
		{
			return;
		}
		for (int32 i = 0; i < Names->Num(); ++i)
		{
			FString Hex = (*Cols)[i].IsValid() ? (*Cols)[i]->AsString() : FString();
			Hex.RemoveFromStart(TEXT("#"));
			OutNames.Add((*Names)[i].IsValid() ? (*Names)[i]->AsString() : FString::Printf(TEXT("CLASS %d"), i));
			// the mask texture is sRGB, so the chip goes through the same sRGB -> linear step
			OutColors.Add(FLinearColor(FColor::FromHex(Hex)));
		}
	};
	ReadTable(TEXT("health_classes"), ServerHealthNames, ServerHealthColors);
	ReadTable(TEXT("native_classes"), ServerNativeNames, ServerNativeColors);
	++ServerTablesSerial;
	if (RequestedMaskClasses == 7 && ServerNativeNames.Num() == 0)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: '%s' lists no native classes - the mask stays in the 4 health classes"), *Name);
	}
}

void ULiveSegComponent::ParseNavCommand(const FString& Json)
{
	if (Json == LastNavJson)
	{
		return;                       // the board repeats the current command on every response
	}
	LastNavJson = Json;
	TSharedPtr<FJsonObject> Root;
	TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Json);
	int32 Seq = 0;
	if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid() || !Root->TryGetNumberField(TEXT("seq"), Seq))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: NAV_COMMAND is not usable JSON (%d chars), ignored"), Json.Len());
		return;
	}
	FBoardNavCommand C;
	C.bValid = true;
	C.Seq = Seq;
	Root->TryGetNumberField(TEXT("mission"), C.Mission);
	Root->TryGetStringField(TEXT("state"), C.State);
	double Speed = 0.0;
	if (Root->TryGetNumberField(TEXT("speed_cms"), Speed))
	{
		C.SpeedCms = static_cast<float>(Speed);
	}
	const TArray<TSharedPtr<FJsonValue>>* Wps = nullptr;
	if (Root->TryGetArrayField(TEXT("waypoints"), Wps) && Wps != nullptr)
	{
		for (const TSharedPtr<FJsonValue>& V : *Wps)
		{
			const TArray<TSharedPtr<FJsonValue>>* P = nullptr;
			if (V.IsValid() && V->TryGetArray(P) && P != nullptr && P->Num() >= 3)
			{
				C.Waypoints.Add(FVector((*P)[0]->AsNumber(), (*P)[1]->AsNumber(), (*P)[2]->AsNumber()));
			}
		}
	}
	const TSharedPtr<FJsonObject>* Patch = nullptr;           // null while there is no patch
	if (Root->TryGetObjectField(TEXT("patch"), Patch) && Patch != nullptr && Patch->IsValid())
	{
		(*Patch)->TryGetNumberField(TEXT("index"), C.PatchIndex);
	}
	Root->TryGetNumberField(TEXT("patches_done"), C.PatchesDone);
	Root->TryGetNumberField(TEXT("patches_total"), C.PatchesTotal);
	Root->TryGetBoolField(TEXT("end"), C.bEnd);
	if (C.Seq != LatestNavCommand.Seq || C.Mission != LatestNavCommand.Mission)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: NAV_COMMAND seq %d mission %d %s, %d waypoints, %.0f cm/s, patch %d, %d/%d done%s"),
			C.Seq, C.Mission, *C.State, C.Waypoints.Num(), C.SpeedCms, C.PatchIndex, C.PatchesDone, C.PatchesTotal,
			C.bEnd ? TEXT(", END") : TEXT(""));
	}
	LatestNavCommand = MoveTemp(C);
}

void ULiveSegComponent::SetNavDoneSeq(int32 Seq)
{
	if (Seq != NavDoneSeq)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: NAV_DONE = seq %d (sent as %d)"), Seq, Seq & 0xFF);
	}
	NavDoneSeq = Seq;
}

void ULiveSegComponent::TakeDetectWindow(float& OutLagMean, float& OutLagMin, float& OutLagMax, int32& OutLagN,
	float& OutAgeShownMean)
{
	OutLagN = LagN;
	OutLagMean = LagN > 0 ? static_cast<float>(LagSumMs / LagN) : 0.0f;
	OutLagMin = LagN > 0 ? LagMinMs : 0.0f;
	OutLagMax = LagN > 0 ? LagMaxMs : 0.0f;
	OutAgeShownMean = AgeShownN > 0 ? static_cast<float>(AgeShownSumMs / AgeShownN) : 0.0f;
	LagSumMs = 0.0;
	LagN = 0;
	LagMinMs = LagMaxMs = 0.0f;
	AgeShownSumMs = 0.0;
	AgeShownN = 0;
}

float ULiveSegComponent::MeasureReefZ() const
{
	// The motion-compensation plane: the reef straight below the camera. Proxy_Collision (the
	// collision heightfield) only covers the centre tiles, so fall back to the DEM mean height
	// the map reports, then to a fixed value.
	if (SegCapture && GetWorld())
	{
		FHitResult Hit;
		FCollisionQueryParams Q(SCENE_QUERY_STAT(CoralReefZ), /*bTraceComplex=*/false, GetOwner());
		const FVector Start = SegCapture->GetComponentLocation();
		if (GetWorld()->LineTraceSingleByChannel(Hit, Start, Start - FVector(0.0, 0.0, 3000.0), ECC_WorldStatic, Q))
		{
			return static_cast<float>(Hit.ImpactPoint.Z);
		}
	}
	if (MapMetrics.bValid && MapMetrics.GridNX > 0)
	{
		return MapMetrics.MeanHeightCm;
	}
	return FallbackReefZCm;
}

void ULiveSegComponent::UpdateCompensatedMask()
{
	if (!LatestMask.IsValid() || CameraFrameId <= 0 || CameraW <= 0 || CameraH <= 0)
	{
		return;
	}
	const FSegResultFrame& M = *LatestMask;
	if (M.FrameId == CompMaskId && CameraFrameId == CompCameraId)
	{
		return;                                 // already current
	}
	const int32 MW = M.Width;
	const int32 MH = M.Height;
	if (!M.bPoseValid || MW <= 0 || MH <= 0 || M.MaskBGRA.Num() != MW * MH * 4)
	{
		bCompensatedValid = false;
		return;
	}
	CompMaskId = M.FrameId;
	CompCameraId = CameraFrameId;

	// Plane-induced homography, evaluated per pixel: the ray through each pixel of the frame on
	// screen A (its own capture pose) meets the horizontal reef plane Z = ReefZ (measured under
	// the camera when the MASK was captured); that point is projected into the mask's camera.
	// The camera model is the one LogCaptureBasis / the health map use (H-FOV, square pixels).
	const int32 W = CameraW;
	const int32 H = CameraH;
	const FMatrix Rd = FRotationMatrix(CameraRot);
	const FMatrix Rm = FRotationMatrix(M.CamRotation);
	const FVector3f Fd(Rd.GetScaledAxis(EAxis::X)), Rr(Rd.GetScaledAxis(EAxis::Y)), Ud(Rd.GetScaledAxis(EAxis::Z));
	const FVector3f Fm(Rm.GetScaledAxis(EAxis::X)), Rmr(Rm.GetScaledAxis(EAxis::Y)), Um(Rm.GetScaledAxis(EAxis::Z));
	const float Thd = FMath::Tan(FMath::DegreesToRadians(CameraFov) * 0.5f);
	const float Tvd = Thd * static_cast<float>(H) / static_cast<float>(W);
	const float Thm = FMath::Tan(FMath::DegreesToRadians(M.FovHDeg) * 0.5f);
	const float Tvm = Thm * static_cast<float>(MH) / static_cast<float>(MW);
	const float CamZ = static_cast<float>(CameraLoc.Z);
	const float PlaneDz = M.ReefZ - CamZ;      // < 0: the reef is below the camera
	const FVector3f D0(CameraLoc - M.CamLocation);
	const uint8* Src = M.MaskBGRA.GetData();

	const int64 Bytes = static_cast<int64>(W) * H * 4;
	uint8* Out = static_cast<uint8*>(FMemory::MallocZeroed(static_cast<SIZE_T>(Bytes)));
	int32 Covered = 0;
	if (PlaneDz < -1.0f)
	{
		for (int32 y = 0; y < H; ++y)
		{
			const float Sv = (y + 0.5f - 0.5f * H) / (0.5f * H);
			const FVector3f RowBase = Fd - Ud * (Sv * Tvd);
			uint8* Dst = Out + static_cast<int64>(y) * W * 4;
			for (int32 x = 0; x < W; ++x, Dst += 4)
			{
				const float Su = (x + 0.5f - 0.5f * W) / (0.5f * W);
				const FVector3f Ray = RowBase + Rr * (Su * Thd);
				if (Ray.Z > -1e-4f)
				{
					continue;                   // at or above the horizon: never meets the reef
				}
				const float T = PlaneDz / Ray.Z;
				const FVector3f Rel = D0 + Ray * T;  // reef point relative to the mask camera
				const float Xc = FVector3f::DotProduct(Rel, Fm);
				if (Xc < 1.0f)
				{
					continue;                   // behind the mask camera
				}
				const float SuM = FVector3f::DotProduct(Rel, Rmr) / (Xc * Thm);
				const float SvM = -FVector3f::DotProduct(Rel, Um) / (Xc * Tvm);
				const int32 Ix = FMath::FloorToInt((SuM + 1.0f) * 0.5f * MW);
				const int32 Iy = FMath::FloorToInt((SvM + 1.0f) * 0.5f * MH);
				if (Ix < 0 || Iy < 0 || Ix >= MW || Iy >= MH)
				{
					continue;                   // outside what the detector saw
				}
				const uint8* S = Src + (static_cast<int64>(Iy) * MW + Ix) * 4;
				Dst[0] = S[0];
				Dst[1] = S[1];
				Dst[2] = S[2];
				Dst[3] = 255;
				++Covered;
			}
		}
	}

	if (CompensatedTexture == nullptr || CompensatedTexture->GetSizeX() != W || CompensatedTexture->GetSizeY() != H)
	{
		CompensatedTexture = UTexture2D::CreateTransient(W, H, PF_B8G8R8A8, TEXT("CoralSegMaskCompensated"));
		if (CompensatedTexture == nullptr)
		{
			FMemory::Free(Out);
			return;
		}
		CompensatedTexture->SRGB = bSegTextureSRGB;     // palette bytes are display-encoded
		CompensatedTexture->Filter = TF_Nearest;          // class colours stay crisp
		CompensatedTexture->AddressX = TA_Clamp;
		CompensatedTexture->AddressY = TA_Clamp;
		CompensatedTexture->NeverStream = true;
		CompensatedTexture->CompressionSettings = TC_VectorDisplacementmap;
		CompensatedTexture->UpdateResource();
	}
	FUpdateTextureRegion2D* Region = new FUpdateTextureRegion2D(0, 0, 0, 0, W, H);
	CompensatedTexture->UpdateTextureRegions(0, 1, Region, static_cast<uint32>(W * 4), 4u, Out,
		[](uint8* SrcData, const FUpdateTextureRegion2D* Regions)
		{
			FMemory::Free(SrcData);
			delete Regions;
		});
	bCompensatedValid = Covered > 0;
}

void ULiveSegComponent::ApplyCommandLine()
{
	// Not "..._seconds=" names: the engine's benchmark switch matches "seconds=" anywhere.
	const TCHAR* Cmd = FCommandLine::Get();
	if (FParse::Param(Cmd, TEXT("sendonly")))
	{
		bSendOnly = true;
	}
	FString HostArg;
	if (FParse::Value(Cmd, TEXT("segserver="), HostArg) && !HostArg.IsEmpty())
	{
		ServerHost = HostArg;
	}
	int32 PortArg = 0;
	if (FParse::Value(Cmd, TEXT("segport="), PortArg) && PortArg > 0 && PortArg < 65536)
	{
		ServerPort = PortArg;
	}
	// detection display: -detectmode= > the saved setting > synced
	DetectMode = FReefWatchSettings::Get().DetectMode;
	ERWDetectMode CmdMode = DetectMode;
	if (FReefWatchSettings::CommandLineDetectMode(CmdMode))
	{
		DetectMode = CmdMode;
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: -detectmode=%s (this run only)"), FReefWatchSettings::DetectModeKey(DetectMode));
	}
	// mask classes: -maskclasses= > the saved setting > 4
	RequestedMaskClasses = FReefWatchSettings::Get().MaskClasses == 7 ? 7 : 4;
	int32 CmdClasses = RequestedMaskClasses;
	if (FReefWatchSettings::CommandLineMaskClasses(CmdClasses))
	{
		RequestedMaskClasses = CmdClasses;
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: -maskclasses=%d (this run only)"), RequestedMaskClasses);
	}
}

void ULiveSegComponent::UpdateSendOnlyState()
{
	// "Online" in send-only = connected and streaming (the -autosurvey start waits on it).
	const bool bConnected = NetClient->IsConnected();
	if (bConnected != bOnline)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: send-only stream to %s:%d %s (%d frames sent)"),
			*ServerHost, ServerPort, bConnected ? TEXT("CONNECTED") : TEXT("DISCONNECTED"), FramesSent);
	}
	bOnline = bConnected;
	if (!bConnected)
	{
		SentFps = 0.0f;
	}
}

void ULiveSegComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	ReleaseResources();
	Super::EndPlay(EndPlayReason);
}

void ULiveSegComponent::CreateResources()
{
	if (bResourcesReady)
	{
		return;
	}

	CaptureWidth = FMath::Clamp(CaptureWidth, 32, 4096);
	CaptureHeight = FMath::Clamp(CaptureHeight, 32, 4096);

	// Mirrors UKismetRenderingLibrary::CreateRenderTarget2D, the route validated in PHASE4_PROBES.md.
	CaptureRT = NewObject<UTextureRenderTarget2D>(this, TEXT("CoralSegCaptureRT"));
	CaptureRT->RenderTargetFormat = bRenderTargetSRGB ? RTF_RGBA8_SRGB : RTF_RGBA8;
	CaptureRT->ClearColor = FLinearColor::Black;
	CaptureRT->bAutoGenerateMips = false;
	CaptureRT->bCanCreateUAV = false;
	CaptureRT->InitAutoFormat(CaptureWidth, CaptureHeight);
	CaptureRT->UpdateResourceImmediate(true);

	SegTexture = UTexture2D::CreateTransient(CaptureWidth, CaptureHeight, PF_B8G8R8A8, TEXT("CoralSegMask"));
	if (SegTexture)
	{
		SegTexture->SRGB = bSegTextureSRGB;
		SegTexture->Filter = TF_Bilinear;
		SegTexture->AddressX = TA_Clamp;
		SegTexture->AddressY = TA_Clamp;
		SegTexture->NeverStream = true;
		SegTexture->CompressionSettings = TC_VectorDisplacementmap;

		// Zero the initial mip so nothing garbage is ever shown before the first mask.
		if (SegTexture->GetPlatformData() && SegTexture->GetPlatformData()->Mips.Num() > 0)
		{
			FTexture2DMipMap& Mip = SegTexture->GetPlatformData()->Mips[0];
			if (void* Data = Mip.BulkData.Lock(LOCK_READ_WRITE))
			{
				FMemory::Memzero(Data, static_cast<SIZE_T>(CaptureWidth) * CaptureHeight * 4);
			}
			Mip.BulkData.Unlock();
		}
		SegTexture->UpdateResource();
	}

	if (SegCapture)
	{
		SegCapture->TextureTarget = CaptureRT;
	}

	bResourcesReady = true;
}

void ULiveSegComponent::ReleaseResources()
{
	if (ReadbackPool.IsValid())
	{
		TSharedPtr<FSegReadbackPool, ESPMode::ThreadSafe> Pool = ReadbackPool;
		ENQUEUE_RENDER_COMMAND(CoralSegReleaseReadback)(
			[Pool](FRHICommandListImmediate& RHICmdList)
			{
				Pool->Release_RenderThread();
			});
		FlushRenderingCommands();
		ReadbackPool.Reset();
	}

	if (NetClient.IsValid())
	{
		NetClient->ShutdownWorker();
		NetClient.Reset();
	}

	if (SegCapture)
	{
		SegCapture->TextureTarget = nullptr;
	}

	CaptureRT = nullptr;
	SegTexture = nullptr;
	MinimapTexture = nullptr;
	MinimapSerial = 0;
	CameraTexture = nullptr;
	CompensatedTexture = nullptr;
	LatestMask.Reset();
	bResourcesReady = false;
	bHasMask = false;
	bOnline = false;
}

void ULiveSegComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	if (!bSegEnabled || !ReadbackPool.IsValid() || !NetClient.IsValid())
	{
		return;
	}

	// With no server there is nobody to send to, and a capture is a SECOND full render of
	// a 28 M splat reef - so idle down to IdleCaptureHz instead of burning the GPU.
	const bool bServerUp = NetClient->IsConnected();
	const float EffectiveHz = bServerUp ? CaptureHz : FMath::Min(CaptureHz, IdleCaptureHz);
	const float Interval = 1.0f / FMath::Max(EffectiveHz, 0.5f);
	CaptureAccumulator += DeltaTime;

	if (CaptureAccumulator >= Interval && bCaptureEnabled && !bClipMode)
	{
		// Do not let a hitch produce a burst of captures.
		CaptureAccumulator = FMath::Fmod(CaptureAccumulator, Interval);
		DoCapture();
	}
	else
	{
		// Keep polling the readback fences even on non-capture ticks so results land promptly.
		TSharedPtr<FSegReadbackPool, ESPMode::ThreadSafe> Pool = ReadbackPool;
		ENQUEUE_RENDER_COMMAND(CoralSegPollReadback)(
			[Pool](FRHICommandListImmediate& RHICmdList)
			{
				Pool->Poll_RenderThread();
			});
	}

	if (bSendOnly)
	{
		UpdateSendOnlyState();
	}
	else
	{
		PumpResults();
	}

	// requests written per second, every mode (send-only's STREAMING box, AUVPERF sent_hz)
	{
		const double Now = FPlatformTime::Seconds();
		FramesSent = SentByOldClients + NetClient->GetSentCount();
		if (Now - SentRateStart >= 1.0)
		{
			SentFps = static_cast<float>((FramesSent - SentAtRateStart) / (Now - SentRateStart));
			SentAtRateStart = FramesSent;
			SentRateStart = Now;
		}
		if (!NetClient->IsConnected())
		{
			SentFps = 0.0f;
		}
	}

	DroppedFrames = NetClient->GetDroppedFrames() + ReadbackPool->SlotStarved.GetValue();

	ReadbackPool->bWantDisplay.store(bWantCameraTexture, std::memory_order_relaxed);
	if (bWantCameraTexture)
	{
		UpdateCameraTexture();
		if (DetectMode == ERWDetectMode::RealtimeMC && !bSendOnly)
		{
			UpdateCompensatedMask();
		}
	}

	if (bHasMask)
	{
		// True end-to-end age of the mask currently on screen: capture -> now.
		TextureAgeMs = static_cast<float>((FPlatformTime::Seconds() - LastMaskCaptureTime) * 1000.0);
		// the HUD's "mask NNN ms old": capture world time -> world time now
		if (LatestMask.IsValid() && LatestMask->CaptureWorldTime > 0.0f && GetWorld())
		{
			MaskAgeMs = FMath::Max(0.0f, (GetWorld()->GetTimeSeconds() - LatestMask->CaptureWorldTime) * 1000.0f);
		}
		else
		{
			MaskAgeMs = TextureAgeMs;
		}
		if (bOnline)
		{
			AgeShownSumMs += MaskAgeMs;
			++AgeShownN;
		}
	}
}

void ULiveSegComponent::DoCapture()
{
	if (SegCapture == nullptr || CaptureRT == nullptr)
	{
		return;
	}

	if (SourceCamera)
	{
		SegCapture->FOVAngle = SourceCamera->FieldOfView;
		if (bMirrorCameraPostProcess)
		{
			SegCapture->PostProcessSettings = SourceCamera->PostProcessSettings;
			SegCapture->PostProcessBlendWeight = SourceCamera->PostProcessBlendWeight;
		}
	}

	if (bOverrideCaptureExposureBias)
	{
		// LEVEL_PREP.md section 5: the capture resolves the same manual exposure darker
		// than the main view. This is the measured compensation; it must be applied AFTER
		// the mirror above, which would otherwise overwrite it every capture.
		SegCapture->PostProcessSettings.bOverride_AutoExposureBias = true;
		SegCapture->PostProcessSettings.AutoExposureBias = CaptureExposureBias;
	}

	SegCapture->TextureTarget = CaptureRT;
	SegCapture->CaptureScene();
	++CapturesIssued;

	FTextureRenderTargetResource* Resource = CaptureRT->GameThread_GetRenderTargetResource();
	if (Resource == nullptr)
	{
		return;
	}

	// ---- stamp everything about THIS capture, right here --------------------------------
	// The pose must be SegCapture's own world transform, not the pawn's: the capture sits at
	// (+72, 0, +8) cm on the hull, which at 5 cm cells is 14.4 cells of along-track error in
	// X alone (STAGE_B1 section 8.1).
	FSegReadbackPool::FCaptureStamp Stamp;
	Stamp.FrameId = NextFrameId++;
	Stamp.Width = CaptureWidth;
	Stamp.Height = CaptureHeight;
	Stamp.CaptureTime = FPlatformTime::Seconds();
	Stamp.bPoseValid = bMapEnabled;
	Stamp.CamLocation = SegCapture->GetComponentLocation();
	Stamp.CamRotation = SegCapture->GetComponentRotation();
	Stamp.FovHDeg = SegCapture->FOVAngle;
	Stamp.WorldTimeSeconds = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0f;
	Stamp.WaterLook = FReefWatchWater::ActiveWireId();    // CSG2 flags bits 8..11, so recordings say which look
	Stamp.bWantNativeClasses = (RequestedMaskClasses == 7); // WANT_NATIVE_CLASSES, per request
	Stamp.bNavDrive = bBoardNavDrive && !bSendOnly;         // NAV_DRIVE + NAV_DONE (board navigation)
	Stamp.NavDone = static_cast<uint8>(NavDoneSeq & 0xFF);
	Stamp.ReefZ = MeasureReefZ();                        // the motion-compensation plane (client side only)

	const double Now = Stamp.CaptureTime;
	// 0.95, not 1.0: captures only happen on the CaptureHz grid (66.7 ms at 15 Hz), so an
	// exact 1/MinimapHz interval would miss the 3rd tick by a hair and ask every 4th instead,
	// delivering 3.75 Hz for a 5 Hz setting. The server applies the real cap.
	const float MinimapInterval = 0.95f / FMath::Max(MinimapHz, 0.01f);
	if (bMapEnabled && (bForceMinimapRequest || (Now - LastMinimapRequestTime) >= MinimapInterval))
	{
		Stamp.bWantMinimap = true;
		bForceMinimapRequest = false;
		LastMinimapRequestTime = Now;
	}
	if (bPendingResetMap)
	{
		Stamp.bResetMap = true;
		bPendingResetMap = false;
	}

	if (bLogCaptureBasisOnce && !bLoggedBasis)
	{
		LogCaptureBasis();
		bLoggedBasis = true;
	}

	TSharedPtr<FSegReadbackPool, ESPMode::ThreadSafe> Pool = ReadbackPool;
	ENQUEUE_RENDER_COMMAND(CoralSegEnqueueReadback)(
		[Pool, Resource, Stamp](FRHICommandListImmediate& RHICmdList)
		{
			Pool->Poll_RenderThread();
			Pool->Enqueue_RenderThread(RHICmdList, Resource, Stamp);
		});
}

bool ULiveSegComponent::IsServerConnected() const
{
	return NetClient.IsValid() && NetClient->IsConnected();
}

void ULiveSegComponent::UpdateCameraTexture()
{
	uint8* Copy = nullptr;
	int32 W = 0, H = 0;
	{
		FScopeLock Lock(&ReadbackPool->DisplayLock);
		const FSegReadbackPool& Pool = *ReadbackPool;
		if (Pool.DisplayNewest < 0)
		{
			return;
		}
		// Synced: the frame the current mask came from, so image and mask line up. Real time:
		// the newest capture (the live view the mask is overlaid on).
		int32 Pick = Pool.DisplayNewest;
		if (DetectMode == ERWDetectMode::Synced && bHasMask && LatestMask.IsValid())
		{
			for (int32 i = 0; i < FSegReadbackPool::NumDisplay; ++i)
			{
				if (Pool.Display[i].FrameId == LatestMask->FrameId && Pool.Display[i].W > 0)
				{
					Pick = i;
					break;
				}
			}
		}
		const FSegReadbackPool::FDisplaySlot& S = Pool.Display[Pick];
		if (static_cast<int32>(S.FrameId) != CameraFrameId && S.W > 0 && S.H > 0 && S.BGRA.Num() == S.W * S.H * 4)
		{
			W = S.W;
			H = S.H;
			Copy = static_cast<uint8*>(FMemory::Malloc(S.BGRA.Num()));
			FMemory::Memcpy(Copy, S.BGRA.GetData(), S.BGRA.Num());
			CameraFrameId = static_cast<int32>(S.FrameId);
			CameraLoc = S.Loc;
			CameraRot = S.Rot;
			CameraFov = S.Fov;
			CameraW = S.W;
			CameraH = S.H;
			LastDisplaySerial = Pool.DisplaySerial;
		}
	}
	if (Copy == nullptr)
	{
		return;
	}
	if (CameraTexture == nullptr || CameraTexture->GetSizeX() != W || CameraTexture->GetSizeY() != H)
	{
		CameraTexture = UTexture2D::CreateTransient(W, H, PF_B8G8R8A8, TEXT("CoralCameraFrame"));
		if (CameraTexture == nullptr)
		{
			FMemory::Free(Copy);
			return;
		}
		// the capture bytes are display-encoded (RTF_RGBA8 holds what the model sees), so sRGB
		// here draws them exactly as they are
		CameraTexture->SRGB = true;
		CameraTexture->Filter = TF_Bilinear;
		CameraTexture->AddressX = TA_Clamp;
		CameraTexture->AddressY = TA_Clamp;
		CameraTexture->NeverStream = true;
		CameraTexture->CompressionSettings = TC_VectorDisplacementmap;
		CameraTexture->UpdateResource();
	}
	FUpdateTextureRegion2D* Region = new FUpdateTextureRegion2D(0, 0, 0, 0, W, H);
	CameraTexture->UpdateTextureRegions(0, 1, Region, static_cast<uint32>(W * 4), 4u, Copy,
		[](uint8* SrcData, const FUpdateTextureRegion2D* Regions)
		{
			FMemory::Free(SrcData);
			delete Regions;
		});
}

void ULiveSegComponent::ResetMap()
{
	// Prefer the net client's sticky counter: the per-capture flag below can be lost when a
	// readback slot is starved or a pending frame is replaced, which would make N a no-op.
	if (NetClient.IsValid())
	{
		NetClient->RequestMapReset();
	}
	else
	{
		bPendingResetMap = true;
	}
	bForceMinimapRequest = true;
	MapMetrics = FAUVMapMetrics();
	UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: RESET_MAP queued (sticky until the server acknowledges)"));
}

void ULiveSegComponent::BeginClipMode()
{
	bClipMode = true;
	ClipFirstId = 0;
	ClipLastId = 0;
	if (ReadbackPool.IsValid())
	{
		ReadbackPool->DropLiveBelowId.store(NextFrameId, std::memory_order_relaxed);
		ReadbackPool->ClearDisplay();
	}
	// screen A re-picks from the clip frames only
	CameraFrameId = 0;
	bCompensatedValid = false;
}

uint32 ULiveSegComponent::SubmitClipFrame(TArray64<uint8>&& BGRA, int32 W, int32 H, bool bForceNativeClasses)
{
	if (!bClipMode || !NetClient.IsValid() || !ReadbackPool.IsValid() || W <= 0 || H <= 0
		|| BGRA.Num() != static_cast<int64>(W) * H * 4)
	{
		return 0;
	}
	FSegRequestPtr Frame = MakeShared<FSegRequestFrame, ESPMode::ThreadSafe>();
	Frame->FrameId = NextFrameId++;
	Frame->Width = W;
	Frame->Height = H;
	Frame->CaptureTime = FPlatformTime::Seconds();
	Frame->WorldTimeSeconds = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0f;
	// No pose: the server must not fold a video of another reef into the Tabuhan map. No minimap
	// request either - nothing changes on the map while the clip plays.
	Frame->bPoseValid = false;
	Frame->FovHDeg = 0.0f;
	Frame->bWantMinimap = false;
	Frame->bResetMap = false;
	Frame->bClipFrame = true;
	// 0 = "not reported": the clip was not seen through the sim's water look
	Frame->WaterLook = 0;
	// a labelled frame is scored in the 7 native classes, whatever the "Mask classes" setting
	Frame->bWantNativeClasses = bForceNativeClasses || (RequestedMaskClasses == 7);
	// board navigation keeps flowing while a clip plays (the pawn holds; the command just waits)
	Frame->bNavDrive = bBoardNavDrive && !bSendOnly;
	Frame->NavDone = static_cast<uint8>(NavDoneSeq & 0xFF);
	Frame->RGB.SetNumUninitialized(W * H * 3);

	TArray<uint8> Disp;
	Disp.SetNumUninitialized(W * H * 4);
	const uint8* Src = BGRA.GetData();
	uint8* Rgb = Frame->RGB.GetData();
	uint8* D = Disp.GetData();
	for (int32 i = 0; i < W * H; ++i, Src += 4, Rgb += 3, D += 4)
	{
		Rgb[0] = Src[2];
		Rgb[1] = Src[1];
		Rgb[2] = Src[0];
		D[0] = Src[0];
		D[1] = Src[1];
		D[2] = Src[2];
		D[3] = 255;
	}
	ReadbackPool->PushDisplay(Frame->FrameId, W, H, MoveTemp(Disp));
	if (ClipFirstId == 0)
	{
		ClipFirstId = Frame->FrameId;
	}
	ClipLastId = Frame->FrameId;
	NetClient->SubmitFrame(Frame);
	return ClipLastId;
}

void ULiveSegComponent::EndClipMode()
{
	if (!bClipMode)
	{
		return;
	}
	bClipMode = false;
	if (ReadbackPool.IsValid())
	{
		ReadbackPool->ClearDisplay();
	}
	// Screen A shows "waiting for the first frame" for one capture instead of a clip frame
	// squeezed into the 16:9 camera screen.
	CameraFrameId = 0;
	CameraTexture = nullptr;
	bCompensatedValid = false;
	CaptureAccumulator = 1.0f / FMath::Max(CaptureHz, 0.5f);   // capture on the next tick
}

bool ULiveSegComponent::HasClipMask() const
{
	return bClipMode && bHasMask && LatestMask.IsValid() && ClipFirstId > 0 && LatestMask->FrameId >= ClipFirstId;
}

void ULiveSegComponent::LogCaptureBasis()
{
	if (SegCapture == nullptr)
	{
		return;
	}

	// The health map re-implements FRotationMatrix in numpy (engine.rotator_basis). This is
	// the one line that lets scripts/healthmap/check_basis.py prove the two agree; STAGE_B1
	// section 8.4 calls it the largest remaining unknown in the stage.
	const FVector Loc = SegCapture->GetComponentLocation();
	const FRotator Rot = SegCapture->GetComponentRotation();
	const FVector Fwd = SegCapture->GetForwardVector();
	const FVector Right = SegCapture->GetRightVector();
	const FVector Up = SegCapture->GetUpVector();
	const float Fov = SegCapture->FOVAngle;

	// The ray through the CONTINUOUS image centre of a 640x360 mask, i.e. u = (W-1)/2 = 319.5,
	// v = (H-1)/2 = 179.5, which the engine's pixel_dirs() maps to su = sv = 0 - so it must
	// come out exactly equal to the forward vector. Computed the same way the engine does it
	// so a mismatch can only be the basis, not the pixel convention.
	const int32 PW = CaptureWidth;
	const int32 PH = CaptureHeight;
	const double U = 0.5 * (PW - 1);
	const double V = 0.5 * (PH - 1);
	const double Su = (U + 0.5 - 0.5 * PW) / (0.5 * PW);
	const double Sv = (V + 0.5 - 0.5 * PH) / (0.5 * PH);
	const double Th = FMath::Tan(FMath::DegreesToRadians(Fov) * 0.5);
	const double Tv = Th * static_cast<double>(PH) / static_cast<double>(PW);
	FVector Ray = Fwd + Right * (Su * Th) - Up * (Sv * Tv);
	Ray.Normalize();

	UE_LOG(LogCoralAUV, Log,
		TEXT("CORALBASIS {\"loc_cm\":[%.6f,%.6f,%.6f],\"rot_pyr_deg\":[%.6f,%.6f,%.6f],")
		TEXT("\"forward\":[%.9f,%.9f,%.9f],\"right\":[%.9f,%.9f,%.9f],\"up\":[%.9f,%.9f,%.9f],")
		TEXT("\"fov_h_deg\":%.6f,\"width\":%d,\"height\":%d,\"pixel\":[%.1f,%.1f],")
		TEXT("\"ray\":[%.9f,%.9f,%.9f]}"),
		Loc.X, Loc.Y, Loc.Z, Rot.Pitch, Rot.Yaw, Rot.Roll,
		Fwd.X, Fwd.Y, Fwd.Z, Right.X, Right.Y, Right.Z, Up.X, Up.Y, Up.Z,
		Fov, PW, PH, U, V, Ray.X, Ray.Y, Ray.Z);
	UE_LOG(LogCoralAUV, Log,
		TEXT("CORALBASIS: compare the line above with the runtime's rotator_basis (pose-basis check)."));
}

bool ULiveSegComponent::ParseMapMetrics(const FString& Json)
{
	TSharedPtr<FJsonObject> Root;
	TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Json);
	if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: MAP_METRICS JSON did not parse (%d chars)"),
			Json.Len());
		return false;
	}

	// Hand-read rather than FJsonObjectConverter so a server that grows a field cannot make
	// the struct fail to populate, and so the names stay visible next to PROTOCOL.md.
	auto Num = [&Root](const TCHAR* Key, double Default = 0.0) -> double
	{
		double Out = Default;
		return Root->TryGetNumberField(Key, Out) ? Out : Default;
	};

	FAUVMapMetrics M;
	M.bValid = true;
	M.FrameId = static_cast<int32>(Num(TEXT("frame_id")));
	M.Frames = static_cast<int32>(Num(TEXT("frames")));
	M.SurveyedCells = static_cast<int32>(Num(TEXT("surveyed_cells")));
	M.SurveyedAreaM2 = static_cast<float>(Num(TEXT("surveyed_area_m2")));
	M.CoverageFraction = static_cast<float>(Num(TEXT("coverage_fraction")));
	M.BleachedFraction = static_cast<float>(Num(TEXT("bleached_fraction")));
	M.BleachedAreaM2 = static_cast<float>(Num(TEXT("bleached_area_m2")));
	M.CellsUpdated = static_cast<int32>(Num(TEXT("cells_updated")));
	M.RaysCast = static_cast<int32>(Num(TEXT("rays_cast")));
	M.RaysHit = static_cast<int32>(Num(TEXT("rays_hit")));
	M.HitRate = static_cast<float>(Num(TEXT("hit_rate")));
	M.MapMs = static_cast<float>(Num(TEXT("map_ms")));

	M.ClassAreaM2.SetNumZeroed(4);
	const TArray<TSharedPtr<FJsonValue>>* Areas = nullptr;
	if (Root->TryGetArrayField(TEXT("class_area_m2"), Areas) && Areas)
	{
		for (int32 i = 0; i < FMath::Min(4, Areas->Num()); ++i)
		{
			M.ClassAreaM2[i] = static_cast<float>((*Areas)[i]->AsNumber());
		}
	}

	const TArray<TSharedPtr<FJsonValue>>* Cell = nullptr;
	if (Root->TryGetArrayField(TEXT("agent_cell"), Cell) && Cell && Cell->Num() >= 2)
	{
		M.AgentCell = FIntPoint(static_cast<int32>((*Cell)[0]->AsNumber()),
			static_cast<int32>((*Cell)[1]->AsNumber()));
	}

	const TSharedPtr<FJsonObject>* Grid = nullptr;
	if (Root->TryGetObjectField(TEXT("grid"), Grid) && Grid && Grid->IsValid())
	{
		M.GridNX = static_cast<int32>((*Grid)->GetNumberField(TEXT("nx")));
		M.GridNY = static_cast<int32>((*Grid)->GetNumberField(TEXT("ny")));
		M.GridCellCm = static_cast<float>((*Grid)->GetNumberField(TEXT("cell_cm")));
		M.MeanHeightCm = static_cast<float>((*Grid)->GetNumberField(TEXT("mean_height_cm")));
		M.ReefCells = static_cast<int32>((*Grid)->GetNumberField(TEXT("reef_cells")));
		const TArray<TSharedPtr<FJsonValue>>* Origin = nullptr;
		if ((*Grid)->TryGetArrayField(TEXT("origin_cm"), Origin) && Origin && Origin->Num() >= 2)
		{
			M.GridOriginCm = FVector2D((*Origin)[0]->AsNumber(), (*Origin)[1]->AsNumber());
		}
	}

	const TSharedPtr<FJsonObject>* Gt = nullptr;
	if (Root->TryGetObjectField(TEXT("gt"), Gt) && Gt && Gt->IsValid())
	{
		M.bHasGroundTruth = true;
		M.GtIoU = static_cast<float>((*Gt)->GetNumberField(TEXT("iou")));
		M.GtPrecision = static_cast<float>((*Gt)->GetNumberField(TEXT("precision")));
		M.GtRecall = static_cast<float>((*Gt)->GetNumberField(TEXT("recall")));
		double Area = 0.0;
		if ((*Gt)->TryGetNumberField(TEXT("gt_area_m2_total"), Area))
		{
			M.GtAreaM2 = static_cast<float>(Area);
		}
	}

	MapMetrics = MoveTemp(M);
	return true;
}

void ULiveSegComponent::UpdateMinimapTexture(const TArray<uint8>& PNG)
{
	IImageWrapperModule& Module = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	TSharedPtr<IImageWrapper> Wrapper = Module.CreateImageWrapper(EImageFormat::PNG);
	if (!Wrapper.IsValid() || !Wrapper->SetCompressed(PNG.GetData(), PNG.Num()))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: MINIMAP_PNG (%d B) is not a PNG"), PNG.Num());
		return;
	}

	TArray64<uint8> Raw;
	if (!Wrapper->GetRaw(Raw))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: MINIMAP_PNG could not be decoded"));
		return;
	}

	const int32 W = static_cast<int32>(Wrapper->GetWidth());
	const int32 H = static_cast<int32>(Wrapper->GetHeight());
	const ERGBFormat Format = Wrapper->GetFormat();
	const int32 BitDepth = Wrapper->GetBitDepth();
	if (W <= 0 || H <= 0 || BitDepth != 8
		|| (Format != ERGBFormat::RGBA && Format != ERGBFormat::BGRA))
	{
		UE_LOG(LogCoralAUV, Warning,
			TEXT("LiveSegComponent: minimap is %dx%d fmt %d depth %d - expected 8-bit RGBA/BGRA"),
			W, H, static_cast<int32>(Format), BitDepth);
		return;
	}
	const int64 Expected = static_cast<int64>(W) * H * 4;
	if (Raw.Num() < Expected)
	{
		return;
	}

	if (MinimapTexture == nullptr || MinimapTexture->GetSizeX() != W || MinimapTexture->GetSizeY() != H)
	{
		MinimapTexture = UTexture2D::CreateTransient(W, H, PF_B8G8R8A8, TEXT("CoralMinimap"));
		if (MinimapTexture == nullptr)
		{
			return;
		}
		// Same SRGB reasoning as SegTexture: the palette bytes are display-encoded, so the
		// canvas must be told to treat them as sRGB or the legend colours come out wrong.
		MinimapTexture->SRGB = bSegTextureSRGB;
		MinimapTexture->Filter = TF_Bilinear;
		MinimapTexture->AddressX = TA_Clamp;
		MinimapTexture->AddressY = TA_Clamp;
		MinimapTexture->NeverStream = true;
		MinimapTexture->CompressionSettings = TC_VectorDisplacementmap;
		MinimapTexture->UpdateResource();
	}

	uint8* Copy = static_cast<uint8*>(FMemory::Malloc(static_cast<SIZE_T>(Expected)));
	if (Format == ERGBFormat::BGRA)
	{
		FMemory::Memcpy(Copy, Raw.GetData(), static_cast<SIZE_T>(Expected));
	}
	else
	{
		// Decoded as RGBA; PF_B8G8R8A8 wants BGRA. 512x512 is ~1 MB at 5 Hz.
		const uint8* Src = Raw.GetData();
		uint8* Dst = Copy;
		for (int64 i = 0; i < static_cast<int64>(W) * H; ++i)
		{
			Dst[0] = Src[2];
			Dst[1] = Src[1];
			Dst[2] = Src[0];
			Dst[3] = Src[3];
			Src += 4;
			Dst += 4;
		}
	}

	FUpdateTextureRegion2D* Region = new FUpdateTextureRegion2D(0, 0, 0, 0, W, H);
	MinimapTexture->UpdateTextureRegions(0, 1, Region, static_cast<uint32>(W * 4), 4u, Copy,
		[](uint8* SrcData, const FUpdateTextureRegion2D* Regions)
		{
			FMemory::Free(SrcData);
			delete Regions;
		});

	++MinimapSerial;
}

void ULiveSegComponent::PumpResults()
{
	FSegResultPtr Result;
	FSegResultPtr Latest;
	FSegResultPtr LatestMetrics;
	FSegResultPtr LatestMinimap;
	FSegResultPtr LatestNav;
	const float WorldNow = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0f;
	while (NetClient->DequeueResult(Result))
	{
		// A streaming link can deliver several results in one tick: the newest mask is drawn,
		// but every result's side channels count (map, minimap, errors, server info, timings).
		Latest = Result;
		++MasksReceived;
		if (OnClipResult && ClipFirstId > 0 && Result->FrameId >= ClipFirstId && Result->FrameId <= ClipLastId)
		{
			OnClipResult(*Result);                 // every clip reply counts, not just the newest per tick
		}
		if (Result->CaptureWorldTime > 0.0f && WorldNow > 0.0f)
		{
			const float Lag = FMath::Max(0.0f, (WorldNow - Result->CaptureWorldTime) * 1000.0f);
			LagMinMs = (LagN == 0) ? Lag : FMath::Min(LagMinMs, Lag);
			LagMaxMs = (LagN == 0) ? Lag : FMath::Max(LagMaxMs, Lag);
			LagSumMs += Lag;
			++LagN;
		}
		if (Result->bHasFrameInfo)
		{
			SrvFramesRx = Result->SrvFramesRx;
			SrvFramesDone = Result->SrvFramesDone;
			SrvFramesSkipped = Result->SrvFramesSkipped;
		}
		if (!Result->ServerInfoJson.IsEmpty())
		{
			ParseServerInfo(Result->ServerInfoJson);
		}
		if (Result->bV2)
		{
			if (!Result->MapMetricsJson.IsEmpty())
			{
				LatestMetrics = Result;
			}
			if (Result->MinimapPNG.Num() > 0)
			{
				LatestMinimap = Result;
			}
			if (!Result->NavCommandJson.IsEmpty())
			{
				LatestNav = Result;
			}
			if (!Result->ServerError.IsEmpty() && Result->ServerError != LastServerError)
			{
				LastServerError = Result->ServerError;
				UE_LOG(LogCoralAUV, Warning, TEXT("LiveSegComponent: server says: %s"), *LastServerError);
			}
		}
	}

	// board navigation: the newest command of this tick (the board repeats it on every response)
	if (LatestNav.IsValid())
	{
		ParseNavCommand(LatestNav->NavCommandJson);
	}

	const double Now = FPlatformTime::Seconds();

	if (Latest.IsValid())
	{
		const double Dt = Now - LastResultTime;
		LastResultTime = Now;

		if (Dt > KINDA_SMALL_NUMBER && Dt < 2.0)
		{
			const float Instant = static_cast<float>(1.0 / Dt);
			SegFps = (SegFps <= 0.0f) ? Instant : FMath::Lerp(SegFps, Instant, 0.2f);
		}

		FrameId = static_cast<int32>(Latest->FrameId);
		LastInferMs = Latest->InferMs;
		LastServerTotalMs = Latest->TotalMs;
		LatencyMs = Latest->LatencyMs;
		LastMaskCaptureTime = Latest->CaptureTime;
		TextureAgeMs = static_cast<float>((Now - Latest->CaptureTime) * 1000.0);

		if (ClassFrac.Num() != 4)
		{
			ClassFrac.SetNumZeroed(4);
		}
		if (Stats.Num() != 4)
		{
			Stats.SetNumZeroed(4);
		}
		for (int32 i = 0; i < 4; ++i)
		{
			ClassFrac[i] = Latest->ClassFrac[i];
			Stats[i] = Latest->Stats[i];
		}
		// the legend / class bar follow what THIS mask is coloured in (4 health or native)
		UpdateMaskClasses(*Latest);

		// Server may legitimately return a different resolution; rebuild the texture if so.
		if (SegTexture == nullptr || SegTexture->GetSizeX() != Latest->Width || SegTexture->GetSizeY() != Latest->Height)
		{
			SegTexture = UTexture2D::CreateTransient(Latest->Width, Latest->Height, PF_B8G8R8A8, TEXT("CoralSegMask"));
			if (SegTexture)
			{
				SegTexture->SRGB = bSegTextureSRGB;
				SegTexture->Filter = TF_Bilinear;
				SegTexture->AddressX = TA_Clamp;
				SegTexture->AddressY = TA_Clamp;
				SegTexture->NeverStream = true;
				SegTexture->CompressionSettings = TC_VectorDisplacementmap;
				SegTexture->UpdateResource();
			}
		}

		if (SegTexture && Latest->MaskBGRA.Num() == Latest->Width * Latest->Height * 4)
		{
			const int32 NumBytes = Latest->MaskBGRA.Num();
			uint8* Copy = static_cast<uint8*>(FMemory::Malloc(NumBytes));
			FMemory::Memcpy(Copy, Latest->MaskBGRA.GetData(), NumBytes);

			FUpdateTextureRegion2D* Region = new FUpdateTextureRegion2D(0, 0, 0, 0, Latest->Width, Latest->Height);

			SegTexture->UpdateTextureRegions(0, 1, Region, static_cast<uint32>(Latest->Width * 4), 4u, Copy,
				[](uint8* SrcData, const FUpdateTextureRegion2D* Regions)
				{
					FMemory::Free(SrcData);
					delete Regions;
				});

			bHasMask = true;
		}

		LatestMask = Latest;

		// ---- protocol v2 extras (newest of each in this tick) ----------------------------
		if (LatestMetrics.IsValid())
		{
			ParseMapMetrics(LatestMetrics->MapMetricsJson);
			MapMetrics.MapMs = LatestMetrics->MapMs;
		}
		if (LatestMinimap.IsValid())
		{
			UpdateMinimapTexture(LatestMinimap->MinimapPNG);
		}
		bProtocolV2Active = NetClient->IsUsingV2();

		if (!bOnline)
		{
			UE_LOG(LogCoralAUV, Log, TEXT("LiveSegComponent: segmentation ONLINE (frame %d, %s)"),
				FrameId, Latest->bV2 ? TEXT("CSG2") : TEXT("CSEG v1"));
		}
		bOnline = true;
		bLoggedOffline = false;
	}
	else
	{
		// streaming: the liveness timeout, not the synced per-request deadline
		const float Timeout = IsRealtimeDisplay() ? FMath::Max(StreamLivenessSeconds, OfflineTimeoutSeconds) : OfflineTimeoutSeconds;
		const bool bTimedOut = (Now - LastResultTime) > Timeout;
		if (bTimedOut || !NetClient->IsConnected())
		{
			if (bOnline && !bLoggedOffline)
			{
				UE_LOG(LogCoralAUV, Warning,
					TEXT("LiveSegComponent: segmentation OFFLINE (no response for %.1f s) - start the detection server (tools/start_server.bat)"),
					Timeout);
				bLoggedOffline = true;
			}
			bOnline = false;
			SegFps = 0.0f;
		}
	}
}
