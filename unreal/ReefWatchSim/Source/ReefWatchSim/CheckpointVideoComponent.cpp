// ReefWatchSim.

#include "CheckpointVideoComponent.h"
#include "AUVHUD.h"
#include "AUVPawn.h"
#include "LiveSegComponent.h"
#include "ReefWatchSettings.h"
#include "ReefWatchSim.h"
#include "SegNetClient.h"

#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Misc/CommandLine.h"
#include "Misc/DateTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "Policies/PrettyJsonPrintPolicy.h"
#include "UnrealClient.h"

namespace
{
	const TCHAR* HealthNames[4] = { TEXT("LIVE"), TEXT("BLEACHED"), TEXT("DEGRADED"), TEXT("OTHER") };

	FString SimRoot()
	{
		return FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectDir(), TEXT(".."), TEXT("..")));
	}

	/** A number written with at most 4 decimals: the JSON writer prints doubles with 17 digits
	 *  (76.833299999999994), so the summary carries the number as its text. */
	TSharedPtr<FJsonValue> Round4(double V)
	{
		FString S = FString::Printf(TEXT("%.4f"), V);
		while (S.Contains(TEXT(".")) && (S.EndsWith(TEXT("0")) || S.EndsWith(TEXT("."))))
		{
			S.LeftChopInline(1);
		}
		return MakeShared<FJsonValueNumberString>(S == TEXT("-0") ? FString(TEXT("0")) : S);
	}

	TSharedPtr<FJsonValue> NumArray(std::initializer_list<double> Values)
	{
		TArray<TSharedPtr<FJsonValue>> A;
		for (double V : Values)
		{
			A.Add(Round4(V));
		}
		return MakeShared<FJsonValueArray>(A);
	}

	// ---- scoring the labelled frames (Python reference: tools/prepare_checkpoint_gt.py) ----

	/** Mask colours, docs/PROTOCOL.md "Classes and palette" (= ULiveSegComponent::BuiltinClassTable). */
	const FColor NativeRgb[7] = { FColor(0xf4, 0xec, 0x75), FColor(0xea, 0x79, 0x79), FColor(0x67, 0xd8, 0x8d),
		FColor(0x6b, 0x4f, 0x3a), FColor(0x68, 0xb9, 0xef), FColor(0xf3, 0x84, 0x00), FColor(0xe5, 0x91, 0xd6) };
	const FColor HealthRgb[4] = { FColor(0, 200, 80), FColor(255, 255, 255), FColor(200, 60, 40), FColor(60, 60, 200) };
	/** Native id -> scheme id (CoralUnreal milestone_eval.LUT7). */
	const uint8 Lut6c[7] = { 0, 1, 2, 1, 3, 4, 5 };    // 6c_lenient: DEAD = ROCK
	const uint8 Lut4c[7] = { 1, 2, 0, 2, 3, 3, 3 };    // 4c_health: LIVE, BLEACHED, DEGRADED, OTHER
	constexpr uint8 GtIgnore = 255;

	uint32 RgbKey(uint8 R, uint8 G, uint8 B)
	{
		return (static_cast<uint32>(R) << 16) | (static_cast<uint32>(G) << 8) | static_cast<uint32>(B);
	}

	/** An 8-bit greyscale PNG of class ids (the GT written by tools/prepare_checkpoint_gt.py). */
	bool LoadGtPng(const FString& Path, TArray<uint8>& Out, int32& OutW, int32& OutH)
	{
		TArray<uint8> Png;
		if (!FFileHelper::LoadFileToArray(Png, *Path))
		{
			return false;
		}
		IImageWrapperModule& Module = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
		TSharedPtr<IImageWrapper> Wrapper = Module.CreateImageWrapper(EImageFormat::PNG);
		TArray64<uint8> Raw;
		if (!Wrapper.IsValid() || !Wrapper->SetCompressed(Png.GetData(), Png.Num()) || !Wrapper->GetRaw(ERGBFormat::Gray, 8, Raw))
		{
			return false;
		}
		OutW = static_cast<int32>(Wrapper->GetWidth());
		OutH = static_cast<int32>(Wrapper->GetHeight());
		if (OutW <= 0 || OutH <= 0 || Raw.Num() != static_cast<int64>(OutW) * OutH)
		{
			return false;
		}
		Out.SetNumUninitialized(OutW * OutH);
		FMemory::Memcpy(Out.GetData(), Raw.GetData(), Out.Num());
		return true;
	}

	/** A 7x7 native confusion matrix with rows and columns mapped through Lut (N x N). */
	TArray<int64> Collapse(const TArray<int64>& Cm7, const uint8* Lut, int32 N)
	{
		TArray<int64> Out;
		Out.SetNumZeroed(N * N);
		for (int32 i = 0; i < 7; ++i)
		{
			for (int32 j = 0; j < 7; ++j)
			{
				Out[Lut[i] * N + Lut[j]] += Cm7[i * 7 + j];
			}
		}
		return Out;
	}

	/** mIoU over the classes whose union is non-empty (milestone_eval.miou_of), IoU < 0 = empty union. */
	struct FCmScore
	{
		double Miou = -1.0;
		double Acc = 0.0;
		TArray<double> Iou;
	};

	FCmScore ScoreCm(const TArray<int64>& Cm, int32 N)
	{
		FCmScore S;
		S.Iou.Init(-1.0, N);
		double Tp = 0.0, Total = 0.0, Sum = 0.0;
		int32 Valid = 0;
		for (int32 c = 0; c < N; ++c)
		{
			double Row = 0.0, Col = 0.0;
			for (int32 k = 0; k < N; ++k)
			{
				Row += static_cast<double>(Cm[c * N + k]);
				Col += static_cast<double>(Cm[k * N + c]);
			}
			const double T = static_cast<double>(Cm[c * N + c]);
			const double Union = Row + Col - T;
			Tp += T;
			Total += Row;
			if (Union > 0.0)
			{
				S.Iou[c] = T / Union;
				Sum += S.Iou[c];
				++Valid;
			}
		}
		S.Miou = Valid > 0 ? Sum / Valid : -1.0;
		S.Acc = Total > 0.0 ? Tp / Total : 0.0;
		return S;
	}

	TSharedPtr<FJsonValue> Round4OrNull(double V)
	{
		if (V >= 0.0)
		{
			return Round4(V);
		}
		return MakeShared<FJsonValueNull>();
	}

	/**
	 * {"7c": {"miou", "acc"}, "6c_lenient": {...}, "4c_health": {...}, "bleached_iou", "n_pixels"}.
	 * Cm7 null = only health classes are known (7c / 6c left out). Cm4 is the 4c_health matrix.
	 */
	TSharedPtr<FJsonObject> ScoreObject(const TArray<int64>* Cm7, const TArray<int64>& Cm4, FString& OutLine)
	{
		TSharedPtr<FJsonObject> S = MakeShared<FJsonObject>();
		auto Put = [&S](const TCHAR* Name, const FCmScore& M)
		{
			TSharedPtr<FJsonObject> E = MakeShared<FJsonObject>();
			E->SetField(TEXT("miou"), Round4OrNull(M.Miou));
			E->SetField(TEXT("acc"), Round4(M.Acc));
			S->SetObjectField(Name, E);
		};
		const FCmScore M4 = ScoreCm(Cm4, 4);
		double Acc = M4.Acc;
		OutLine.Reset();
		if (Cm7)
		{
			const FCmScore M7 = ScoreCm(*Cm7, 7);
			const FCmScore M6 = ScoreCm(Collapse(*Cm7, Lut6c, 6), 6);
			Put(TEXT("7c"), M7);
			Put(TEXT("6c_lenient"), M6);
			Acc = M7.Acc;
			OutLine = FString::Printf(TEXT("mIoU 7c %.3f | 6c %.3f | 4c %.3f"), M7.Miou, M6.Miou, M4.Miou);
		}
		else
		{
			OutLine = FString::Printf(TEXT("mIoU 4c %.3f (health classes only)"), M4.Miou);
		}
		Put(TEXT("4c_health"), M4);
		// BLEACHED is a class of its own in every scheme, so its IoU is the same in all three
		S->SetField(TEXT("bleached_iou"), Round4OrNull(M4.Iou[1]));
		int64 NPix = 0;
		for (int64 V : Cm4)
		{
			NPix += V;
		}
		S->SetNumberField(TEXT("n_pixels"), static_cast<double>(NPix));
		OutLine += FString::Printf(TEXT(" | BLEACHED IoU %s | acc %.3f"),
			M4.Iou[1] >= 0.0 ? *FString::Printf(TEXT("%.3f"), M4.Iou[1]) : TEXT("-"), Acc);
		return S;
	}
}

UCheckpointVideoComponent::UCheckpointVideoComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	// a clip waits with the game while it is paused (the Esc menu)
	PrimaryComponentTick.bTickEvenWhenPaused = false;
}

void UCheckpointVideoComponent::BeginPlay()
{
	Super::BeginPlay();
	ParseCommandLine();
	bManifestOk = LoadManifest();

	TArray<FString> Names;
	int32 Labelled = 0;
	for (int32 I : Playlist)
	{
		Names.Add(Clips[I].Name);
		Labelled += Clips[I].Pins.Num();
	}
	if (bManifestOk)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT: %d per survey (-checkpoints=), playlist %s (%d labelled frames scored against Baseline GT), K plays one on demand; summaries -> %s"),
			NumCheckpoints, *FString::Join(Names, TEXT(",")), Labelled, *SummaryPath);
	}
}

void UCheckpointVideoComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (Phase != EPhase::Idle)
	{
		if (ULiveSegComponent* Seg = GetSeg())
		{
			Seg->OnClipResult = nullptr;
			Seg->EndClipMode();
		}
		Phase = EPhase::Idle;
		HoldRun = INDEX_NONE;
	}
	Super::EndPlay(EndPlayReason);
}

void UCheckpointVideoComponent::ParseCommandLine()
{
	const TCHAR* Cmd = FCommandLine::Get();
	int32 N = NumCheckpoints;
	if (FParse::Value(Cmd, TEXT("checkpoints="), N))
	{
		NumCheckpoints = FMath::Max(0, N);
	}
	// checkpoints.json goes next to the survey's own outputs when the launcher says where they
	// are (tools\run_demo.bat autosurvey passes -rwoutdir=out\survey_<stamp>), else into Saved/
	FString OutDir;
	if (FParse::Value(Cmd, TEXT("rwoutdir="), OutDir) && !OutDir.IsEmpty())
	{
		SummaryPath = FPaths::Combine(FPaths::ConvertRelativePathToFull(OutDir), TEXT("checkpoints.json"));
	}
	else
	{
		SummaryPath = FPaths::Combine(FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()),
			FString::Printf(TEXT("checkpoints_%s.json"), *FDateTime::Now().ToString(TEXT("%Y%m%d_%H%M%S"))));
	}
	FParse::Value(Cmd, TEXT("checkpointshot="), ShotPrefix);
}

bool UCheckpointVideoComponent::LoadManifest()
{
	const FString Root = FPaths::IsRelative(ClipsDir) ? FPaths::Combine(SimRoot(), ClipsDir) : ClipsDir;
	const FString Path = FPaths::Combine(Root, TEXT("manifest.json"));
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *Path))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: %s not found - video checkpoints are off (run tools\\prepare_checkpoint_clips.py)"), *Path);
		return false;
	}
	TSharedPtr<FJsonObject> Obj;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	const TArray<TSharedPtr<FJsonValue>>* Arr = nullptr;
	if (!FJsonSerializer::Deserialize(Reader, Obj) || !Obj.IsValid() || !Obj->TryGetArrayField(TEXT("clips"), Arr) || Arr == nullptr)
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: %s has no \"clips\" - video checkpoints are off"), *Path);
		return false;
	}

	TArray<FString> Defaults;
	for (const TSharedPtr<FJsonValue>& V : *Arr)
	{
		const TSharedPtr<FJsonObject>* C = nullptr;
		if (!V.IsValid() || !V->TryGetObject(C) || C == nullptr)
		{
			continue;
		}
		FClip Clip;
		(*C)->TryGetStringField(TEXT("name"), Clip.Name);
		(*C)->TryGetStringField(TEXT("location"), Clip.Location);
		(*C)->TryGetStringField(TEXT("verdict"), Clip.Verdict);
		FString Dir;
		(*C)->TryGetStringField(TEXT("frames_dir"), Dir);
		Clip.FramesDir = FPaths::Combine(Root, Dir);
		Clip.Pattern = TEXT("%04d.jpg");
		(*C)->TryGetStringField(TEXT("frame_pattern"), Clip.Pattern);
		(*C)->TryGetNumberField(TEXT("first_frame"), Clip.FirstFrame);
		(*C)->TryGetNumberField(TEXT("frames"), Clip.Frames);
		(*C)->TryGetNumberField(TEXT("w"), Clip.W);
		(*C)->TryGetNumberField(TEXT("h"), Clip.H);
		double Fps = 24.0;
		(*C)->TryGetNumberField(TEXT("fps"), Fps);
		Clip.Fps = static_cast<float>(FMath::Clamp(Fps, 1.0, 120.0));
		const TArray<TSharedPtr<FJsonValue>>* Pins = nullptr;
		if ((*C)->TryGetArrayField(TEXT("pinned_photos"), Pins) && Pins)
		{
			TArray<FString> P;
			for (const TSharedPtr<FJsonValue>& PV : *Pins)
			{
				const TSharedPtr<FJsonObject>* PO = nullptr;
				FString Id, Status, Gt;
				int32 Frame = 0;
				if (PV.IsValid() && PV->TryGetObject(PO) && PO && (*PO)->TryGetStringField(TEXT("image_id"), Id))
				{
					(*PO)->TryGetNumberField(TEXT("frame"), Frame);
					(*PO)->TryGetStringField(TEXT("status"), Status);
					if (Status == TEXT("pinned"))
					{
						P.Add(FString::Printf(TEXT("%s@%d"), *Id, Frame));
						// this frame IS the labelled photo: score it (gt from tools/prepare_checkpoint_gt.py)
						if ((*PO)->TryGetStringField(TEXT("gt"), Gt) && !Gt.IsEmpty() && Frame >= 0 && Frame < Clip.Frames)
						{
							FClip::FPin Pin;
							(*PO)->TryGetStringField(TEXT("key"), Pin.Key);
							Pin.ImageId = Id;
							Pin.Frame = Frame;
							Pin.GtRel = Gt;
							Pin.GtPath = FPaths::Combine(Root, Gt);
							Clip.Pins.Add(MoveTemp(Pin));
						}
					}
				}
			}
			Clip.Pinned = FString::Join(P, TEXT(" "));
			Clip.Pins.Sort([](const FClip::FPin& A, const FClip::FPin& B) { return A.Frame < B.Frame; });
		}
		bool bDefault = false;
		(*C)->TryGetBoolField(TEXT("in_default_playlist"), bDefault);
		if (Clip.Name.IsEmpty() || Clip.Frames <= 0 || !IFileManager::Get().DirectoryExists(*Clip.FramesDir))
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: clip '%s' skipped (no frames in %s)"), *Clip.Name, *Clip.FramesDir);
			continue;
		}
		if (bDefault)
		{
			Defaults.Add(Clip.Name);
		}
		Clips.Add(MoveTemp(Clip));
	}
	// the manifest's own order for the default playlist, if it lists one
	const TArray<TSharedPtr<FJsonValue>>* DefArr = nullptr;
	if (Obj->TryGetArrayField(TEXT("default_playlist"), DefArr) && DefArr && DefArr->Num() > 0)
	{
		Defaults.Reset();
		for (const TSharedPtr<FJsonValue>& V : *DefArr)
		{
			Defaults.Add(V->AsString());
		}
	}

	auto FindClip = [this](const FString& Name)
	{
		return Clips.IndexOfByPredicate([&Name](const FClip& C) { return C.Name.Equals(Name, ESearchCase::IgnoreCase); });
	};
	FString Override;
	if (FParse::Value(FCommandLine::Get(), TEXT("checkpointclips="), Override, /*bShouldStopOnSeparator=*/false))
	{
		TArray<FString> Parts;
		Override.ParseIntoArray(Parts, TEXT(","));
		for (FString& P : Parts)
		{
			P.TrimStartAndEndInline();
			const int32 I = FindClip(P);
			if (I == INDEX_NONE)
			{
				UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: -checkpointclips= names an unknown clip '%s' (skipped)"), *P);
				continue;
			}
			Playlist.Add(I);
		}
	}
	if (Playlist.Num() == 0)
	{
		for (const FString& Name : Defaults)
		{
			const int32 I = FindClip(Name);
			if (I != INDEX_NONE)
			{
				Playlist.Add(I);
			}
		}
	}
	if (Playlist.Num() == 0)
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: no playable clip in %s - video checkpoints are off"), *Path);
		return false;
	}
	return true;
}

AAUVPawn* UCheckpointVideoComponent::GetPawn() const
{
	return Cast<AAUVPawn>(GetOwner());
}

ULiveSegComponent* UCheckpointVideoComponent::GetSeg() const
{
	const AAUVPawn* Pawn = GetPawn();
	return Pawn ? Pawn->GetLiveSeg() : nullptr;
}

FString UCheckpointVideoComponent::GetClipName() const
{
	return Clips.IsValidIndex(CurClip) ? Clips[CurClip].Name : FString();
}

FString UCheckpointVideoComponent::GetClipLocation() const
{
	return Clips.IsValidIndex(CurClip) ? Clips[CurClip].Location : FString();
}

int32 UCheckpointVideoComponent::GetFrameCount() const
{
	return Clips.IsValidIndex(CurClip) ? Clips[CurClip].Frames : 0;
}

int32 UCheckpointVideoComponent::GetClipWidth() const
{
	return Clips.IsValidIndex(CurClip) ? Clips[CurClip].W : 0;
}

int32 UCheckpointVideoComponent::GetClipHeight() const
{
	return Clips.IsValidIndex(CurClip) ? Clips[CurClip].H : 0;
}

float UCheckpointVideoComponent::GetClipFps() const
{
	return Clips.IsValidIndex(CurClip) ? Clips[CurClip].Fps : 0.0f;
}

void UCheckpointVideoComponent::PlanSurvey(int32 StartIndex, float LimitSeconds)
{
	Thresholds.Reset();
	CumLenCm.Reset();
	NextThreshold = 0;
	PlannedRouteNum = 0;
	const AAUVPawn* Pawn = GetPawn();
	if (Pawn == nullptr || NumCheckpoints <= 0 || !bManifestOk || Pawn->AutopilotWaypoints.Num() < 2)
	{
		if (NumCheckpoints <= 0)
		{
			UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT: none planned (-checkpoints=0)"));
		}
		return;
	}
	const TArray<FVector>& Wps = Pawn->AutopilotWaypoints;
	CumLenCm.SetNumZeroed(Wps.Num());
	for (int32 i = 1; i < Wps.Num(); ++i)
	{
		CumLenCm[i] = CumLenCm[i - 1] + FVector::Dist2D(Wps[i - 1], Wps[i]);
	}
	const double Start = CumLenCm[FMath::Clamp(StartIndex, 0, Wps.Num() - 1)];
	double End = CumLenCm.Last();
	if (LimitSeconds > 0.0f)
	{
		// only the part the survey can fly before -autosurveylimit stops it (pauses do not count)
		End = FMath::Min(End, Start + LimitSeconds * FMath::Min(Pawn->AutopilotSpeed, Pawn->MaxSpeed));
	}
	TArray<FString> At;
	for (int32 k = 1; k <= NumCheckpoints; ++k)
	{
		Thresholds.Add(Start + (End - Start) * k / (NumCheckpoints + 1));
		At.Add(FString::Printf(TEXT("%.1f"), Thresholds.Last() / 100.0));
	}
	PlannedRouteNum = Wps.Num();
	UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT: plan %d checkpoint(s) at %s m along the route (flown part %.1f - %.1f m of %.1f m%s)"),
		NumCheckpoints, *FString::Join(At, TEXT(", ")), Start / 100.0, End / 100.0, CumLenCm.Last() / 100.0,
		LimitSeconds > 0.0f ? *FString::Printf(TEXT(", -autosurveylimit=%.0f"), LimitSeconds) : TEXT(""));
}

double UCheckpointVideoComponent::RouteProgressCm() const
{
	const AAUVPawn* Pawn = GetPawn();
	if (Pawn == nullptr || CumLenCm.Num() != Pawn->AutopilotWaypoints.Num() || CumLenCm.Num() == 0)
	{
		return -1.0;
	}
	const int32 Idx = FMath::Clamp(Pawn->AutopilotIndex, 0, CumLenCm.Num() - 1);
	const double ToWp = FVector::Dist2D(Pawn->GetActorLocation(), Pawn->AutopilotWaypoints[Idx]);
	const double Lower = Idx > 0 ? CumLenCm[Idx - 1] : 0.0;
	return FMath::Clamp(CumLenCm[Idx] - ToWp, Lower, CumLenCm[Idx]);
}

void UCheckpointVideoComponent::TriggerOnDemand()
{
	if (Phase != EPhase::Idle)
	{
		Finish(TEXT("stopped early (K)"));
		return;
	}
	Begin(/*bOnDemand=*/true);
}

void UCheckpointVideoComponent::Cancel()
{
	Thresholds.Reset();
	NextThreshold = 0;
	if (Phase == EPhase::Idle)
	{
		return;
	}
	if (ULiveSegComponent* Seg = GetSeg())
	{
		Seg->OnClipResult = nullptr;
		Seg->EndClipMode();
	}
	Phase = EPhase::Idle;
	HoldRun = INDEX_NONE;
	UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT: clip %s cancelled"), *GetClipName());
}

void UCheckpointVideoComponent::Begin(bool bOnDemand)
{
	AAUVPawn* Pawn = GetPawn();
	ULiveSegComponent* Seg = GetSeg();
	if (!bManifestOk || Playlist.Num() == 0 || Pawn == nullptr || Seg == nullptr || !Seg->bSegEnabled)
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: cannot play a clip (%s)"),
			!bManifestOk ? TEXT("no clips - see data/checkpoint_clips/README.md") : TEXT("no detection component"));
		return;
	}
	CurClip = Playlist[ClipCounter % Playlist.Num()];
	++ClipCounter;
	bCurOnDemand = bOnDemand;
	if (bOnDemand)
	{
		CurNumber = ++OnDemandCount;
		CurOf = 0;
	}
	else
	{
		CurNumber = NextThreshold;          // already advanced past this checkpoint
		CurOf = Thresholds.Num();
	}

	Answered = 0;
	LastAnsweredId = 0;
	for (double& S : HealthSum)
	{
		S = 0.0;
	}
	NativeSum.Reset();
	NativeN = 0;
	MaxProbSum = 0.0;
	InferMsSum = 0.0;
	FramesShown = FramesSent = FailedFrames = 0;
	ShownIndex = -1;
	PlayTime = DrainTime = 0.0f;
	bShotTaken = false;
	StartWorldTime = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0f;
	StartLocation = Pawn->GetActorLocation();
	StartProgressCm = RouteProgressCm();
	StartWaypoint = Pawn->AutopilotIndex;
	MapFramesAtStart = Seg->MapMetrics.bValid ? Seg->MapMetrics.Frames : -1;
	MapFramesAtFirstReply = -1;

	const FClip& C = Clips[CurClip];
	// the labelled frames of this clip and their ground truth (test labels, evaluation only)
	PinRuns.Reset();
	HoldRun = INDEX_NONE;
	HoldTime = 0.0f;
	for (int32 i = 0; i < C.Pins.Num(); ++i)
	{
		FPinRun& P = PinRuns.AddDefaulted_GetRef();
		P.Pin = i;
		if (!LoadGtPng(C.Pins[i].GtPath, P.Gt, P.GtW, P.GtH))
		{
			P.Gt.Reset();
			P.Status = TEXT("gt_unreadable");
			UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: ground truth %s unreadable - frame %d of %s is not scored (tools/prepare_checkpoint_gt.py)"),
				*C.Pins[i].GtPath, C.Pins[i].Frame, *C.Name);
		}
	}

	Seg->BeginClipMode();
	Seg->OnClipResult = [this](const FSegResultFrame& R) { OnClipReply(R); };
	Phase = EPhase::Playing;

	UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT %s start: clip %s (%s) %d frames %dx%d @ %.0f fps, %d labelled frame(s); AUV at (%.0f, %.0f, %.0f) cm, waypoint %d, route %.1f m, world t %.1f s, map frames %d"),
		bOnDemand ? *FString::Printf(TEXT("K%d"), CurNumber) : *FString::Printf(TEXT("%d/%d"), CurNumber, CurOf),
		*C.Name, *C.Location, C.Frames, C.W, C.H, C.Fps, C.Pins.Num(), StartLocation.X, StartLocation.Y, StartLocation.Z,
		StartWaypoint + 1, StartProgressCm / 100.0, StartWorldTime, MapFramesAtStart);
	ShowFrame(0);
}

int32 UCheckpointVideoComponent::FindPinRun(int32 Index) const
{
	if (!Clips.IsValidIndex(CurClip))
	{
		return INDEX_NONE;
	}
	const FClip& C = Clips[CurClip];
	for (int32 i = 0; i < PinRuns.Num(); ++i)
	{
		if (C.Pins.IsValidIndex(PinRuns[i].Pin) && C.Pins[PinRuns[i].Pin].Frame == Index)
		{
			return i;
		}
	}
	return INDEX_NONE;
}

FString UCheckpointVideoComponent::FramePath(const FClip& C, int32 Index) const
{
	// "%0Nd<suffix>" (what prepare_checkpoint_clips.py writes); a runtime format string cannot go
	// through Printf
	int32 Width = 4;
	FString Suffix = TEXT(".jpg");
	int32 D = INDEX_NONE;
	if (C.Pattern.StartsWith(TEXT("%0")) && C.Pattern.FindChar(TEXT('d'), D) && D > 2)
	{
		Width = FCString::Atoi(*C.Pattern.Mid(2, D - 2));
		Suffix = C.Pattern.Mid(D + 1);
	}
	FString Num = FString::FromInt(C.FirstFrame + Index);
	while (Num.Len() < Width)
	{
		Num = TEXT("0") + Num;
	}
	return FPaths::Combine(C.FramesDir, Num + Suffix);
}

void UCheckpointVideoComponent::ShowFrame(int32 Index)
{
	ULiveSegComponent* Seg = GetSeg();
	if (Seg == nullptr || !Clips.IsValidIndex(CurClip))
	{
		return;
	}
	ShownIndex = Index;
	const int32 Run = FindPinRun(Index);
	FPinRun* Pin = (Run != INDEX_NONE && PinRuns[Run].Gt.Num() > 0) ? &PinRuns[Run] : nullptr;
	const FString Path = FramePath(Clips[CurClip], Index);
	TArray<uint8> Jpeg;
	IImageWrapperModule& Module = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	TSharedPtr<IImageWrapper> Wrapper = Module.CreateImageWrapper(EImageFormat::JPEG);
	TArray64<uint8> Raw;
	if (!FFileHelper::LoadFileToArray(Jpeg, *Path) || !Wrapper.IsValid() || !Wrapper->SetCompressed(Jpeg.GetData(), Jpeg.Num())
		|| !Wrapper->GetRaw(ERGBFormat::BGRA, 8, Raw))
	{
		if (FailedFrames++ == 0)
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: could not read %s"), *Path);
		}
		if (Pin)
		{
			Pin->Status = TEXT("frame_unreadable");
		}
		return;
	}
	++FramesShown;
	const int32 W = static_cast<int32>(Wrapper->GetWidth());
	const int32 H = static_cast<int32>(Wrapper->GetHeight());
	// a labelled frame asks for the 7 native classes whatever the "Mask classes" setting
	const uint32 Id = Seg->SubmitClipFrame(MoveTemp(Raw), W, H, /*bForceNativeClasses=*/Pin != nullptr);
	if (Id != 0)
	{
		++FramesSent;
	}
	if (Pin == nullptr)
	{
		return;
	}
	Pin->SentId = Id;
	if (Seg->bSendOnly)
	{
		Pin->Status = TEXT("send_only");            // no replies to score; the clip does not wait
	}
	else if (Id == 0)
	{
		Pin->Status = TEXT("not_sent");
	}
	else
	{
		// hold the clip on this frame until its reply is in (TickComponent), so it is not
		// replaced by the next frame in the client's newest-wins slot or skipped by the server
		Pin->Status = TEXT("waiting");
		Pin->bHeld = true;
		HoldRun = Run;
		HoldTime = 0.0f;
	}
}

void UCheckpointVideoComponent::OnClipReply(const FSegResultFrame& R)
{
	++Answered;
	LastAnsweredId = FMath::Max(LastAnsweredId, R.FrameId);
	for (int32 i = 0; i < 4; ++i)
	{
		HealthSum[i] += R.ClassFrac[i];
	}
	if (R.NativeClassFrac.Num() > 0)
	{
		if (NativeSum.Num() != R.NativeClassFrac.Num())
		{
			NativeSum.Init(0.0, R.NativeClassFrac.Num());
			NativeN = 0;
		}
		for (int32 i = 0; i < NativeSum.Num(); ++i)
		{
			NativeSum[i] += R.NativeClassFrac[i];
		}
		++NativeN;
	}
	MaxProbSum += R.Stats[0];
	InferMsSum += R.InferMs;

	// the reply to a labelled frame (FrameId = the frame the mask came from); a late reply after
	// the hold gave up still counts
	for (FPinRun& P : PinRuns)
	{
		if (!P.bReplied && P.SentId != 0 && R.FrameId == P.SentId && P.Gt.Num() > 0)
		{
			ScorePin(P, R);
			break;
		}
	}
}

void UCheckpointVideoComponent::ScorePin(FPinRun& P, const FSegResultFrame& R)
{
	P.bReplied = true;
	const int32 MW = R.Width;
	const int32 MH = R.Height;
	if (MW <= 0 || MH <= 0 || R.MaskBGRA.Num() != MW * MH * 4 || P.GtW <= 0 || P.GtH <= 0)
	{
		P.Status = TEXT("reply_unusable");
		P.Note = FString::Printf(TEXT("mask %dx%d with %d bytes"), MW, MH, R.MaskBGRA.Num());
		return;
	}
	// mask colour -> class id in both palettes (the wire mask is lossless: exact match, else 255)
	uint32 NativeKey[7];
	uint32 HealthKey[4];
	for (int32 c = 0; c < 7; ++c)
	{
		NativeKey[c] = RgbKey(NativeRgb[c].R, NativeRgb[c].G, NativeRgb[c].B);
	}
	for (int32 c = 0; c < 4; ++c)
	{
		HealthKey[c] = RgbKey(HealthRgb[c].R, HealthRgb[c].G, HealthRgb[c].B);
	}
	TArray<uint8> NativeIds;
	TArray<uint8> HealthIds;
	NativeIds.SetNumUninitialized(MW * MH);
	HealthIds.SetNumUninitialized(MW * MH);
	int64 NNative = 0, NHealth = 0;
	const uint8* M = R.MaskBGRA.GetData();
	for (int32 i = 0; i < MW * MH; ++i, M += 4)
	{
		const uint32 K = RgbKey(M[2], M[1], M[0]);      // MaskBGRA is B, G, R, A
		uint8 N = GtIgnore, H = GtIgnore;
		for (int32 c = 0; c < 7; ++c)
		{
			if (K == NativeKey[c]) { N = static_cast<uint8>(c); break; }
		}
		for (int32 c = 0; c < 4; ++c)
		{
			if (K == HealthKey[c]) { H = static_cast<uint8>(c); break; }
		}
		NativeIds[i] = N;
		HealthIds[i] = H;
		NNative += (N != GtIgnore) ? 1 : 0;
		NHealth += (H != GtIgnore) ? 1 : 0;
	}
	// CLASS_FRAC_NATIVE present = native colours (PROTOCOL.md); without it a server that ignored
	// WANT_NATIVE_CLASSES answered in the 4 health colours - or, a PC server started with
	// --mask-classes native, in native colours anyway: go by the palette the pixels match
	P.bNative = R.NativeClassFrac.Num() > 0 || NNative >= NHealth;
	const TArray<uint8>& Ids = P.bNative ? NativeIds : HealthIds;
	const int32 N = P.bNative ? 7 : 4;
	P.Cm.Init(0, N * N);
	P.Unmatched = 0;
	P.MaskW = MW;
	P.MaskH = MH;
	for (int32 y = 0; y < P.GtH; ++y)
	{
		// nearest mask pixel when the reply is not at the GT size (servers echo the request size)
		const int32 My = static_cast<int32>(static_cast<int64>(y) * MH / P.GtH);
		for (int32 x = 0; x < P.GtW; ++x)
		{
			const uint8 G = P.Gt[y * P.GtW + x];
			if (G >= 7)
			{
				continue;                                // 255 = outside the photo / unlabelled
			}
			const int32 Mx = static_cast<int32>(static_cast<int64>(x) * MW / P.GtW);
			const uint8 Pred = Ids[My * MW + Mx];
			if (Pred == GtIgnore)
			{
				++P.Unmatched;
				continue;
			}
			const int32 Row = P.bNative ? G : Lut4c[G];
			++P.Cm[Row * N + Pred];
		}
	}
	P.Status = TEXT("scored");
	if (!P.bNative)
	{
		P.Note = TEXT("scored in the 4 health classes only: the server answered without CLASS_FRAC_NATIVE (it did not honour WANT_NATIVE_CLASSES), so 7c and 6c_lenient are not available");
	}
	if (Clips.IsValidIndex(CurClip) && Clips[CurClip].Pins.IsValidIndex(P.Pin))
	{
		const FClip::FPin& Pin = Clips[CurClip].Pins[P.Pin];
		FString Line;
		const TArray<int64> Cm4 = P.bNative ? Collapse(P.Cm, Lut4c, 4) : P.Cm;
		ScoreObject(P.bNative ? &P.Cm : nullptr, Cm4, Line);
		const bool bHeldNow = PinRuns.IsValidIndex(HoldRun) && &PinRuns[HoldRun] == &P;
		UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT_SCORE %s frame %d = Baseline photo %s (frame id %u, %s classes, %s %.2f s): %s"),
			*Clips[CurClip].Name, Pin.Frame, *Pin.ImageId, R.FrameId, P.bNative ? TEXT("7 native") : TEXT("4 health"),
			bHeldNow ? TEXT("held") : TEXT("late, after a hold of"), bHeldNow ? HoldTime : P.WaitS, *Line);
	}
}

int32 UCheckpointVideoComponent::PoolPinScores(TArray<int64>& Pool7, TArray<int64>& Pool4, int32& OutNative) const
{
	Pool7.Init(0, 49);
	Pool4.Init(0, 16);
	OutNative = 0;
	int32 Scored = 0;
	for (const FPinRun& P : PinRuns)
	{
		if (P.Status != TEXT("scored"))
		{
			continue;
		}
		++Scored;
		const TArray<int64> Cm4 = P.bNative ? Collapse(P.Cm, Lut4c, 4) : P.Cm;
		for (int32 i = 0; i < 16; ++i)
		{
			Pool4[i] += Cm4[i];
		}
		if (P.bNative)
		{
			++OutNative;
			for (int32 i = 0; i < 49; ++i)
			{
				Pool7[i] += P.Cm[i];
			}
		}
	}
	return Scored;
}

FString UCheckpointVideoComponent::GetScoreLine() const
{
	if (Phase == EPhase::Idle || !Clips.IsValidIndex(CurClip) || PinRuns.Num() == 0)
	{
		return FString();
	}
	const FClip& C = Clips[CurClip];
	if (PinRuns.IsValidIndex(HoldRun) && C.Pins.IsValidIndex(PinRuns[HoldRun].Pin))
	{
		const FClip::FPin& Pin = C.Pins[PinRuns[HoldRun].Pin];
		return FString::Printf(TEXT("LABELLED FRAME %d = Baseline test photo %s: waiting for its mask (%.1f / %.1f s)"),
			Pin.Frame + 1, *Pin.ImageId, HoldTime, PinHoldSeconds);
	}
	TArray<int64> Pool7, Pool4;
	int32 NNative = 0;
	const int32 Scored = PoolPinScores(Pool7, Pool4, NNative);
	if (Scored == 0)
	{
		return FString::Printf(TEXT("SCORE vs Baseline labels: %d labelled frame(s) in this clip, none scored yet"), PinRuns.Num());
	}
	FString Line;
	ScoreObject(NNative == Scored ? &Pool7 : nullptr, Pool4, Line);
	return FString::Printf(TEXT("SCORE vs Baseline labels (%d/%d labelled frames): %s"), Scored, PinRuns.Num(), *Line);
}

void UCheckpointVideoComponent::WritePinScores(const TSharedPtr<FJsonObject>& O, FString& OutLogText) const
{
	OutLogText.Reset();
	if (!Clips.IsValidIndex(CurClip) || PinRuns.Num() == 0)
	{
		return;
	}
	const FClip& C = Clips[CurClip];
	TArray<TSharedPtr<FJsonValue>> Frames;
	int32 Held = 0, NoReply = 0;
	for (const FPinRun& P : PinRuns)
	{
		const FClip::FPin& Pin = C.Pins[P.Pin];
		TSharedPtr<FJsonObject> F = MakeShared<FJsonObject>();
		F->SetStringField(TEXT("key"), Pin.Key);
		F->SetStringField(TEXT("image_id"), Pin.ImageId);
		F->SetNumberField(TEXT("frame"), Pin.Frame);
		F->SetStringField(TEXT("gt"), Pin.GtRel);
		F->SetStringField(TEXT("status"), P.Status);
		F->SetNumberField(TEXT("frame_id"), P.SentId);
		F->SetBoolField(TEXT("held"), P.bHeld);
		F->SetField(TEXT("wait_s"), Round4(P.WaitS));
		F->SetBoolField(TEXT("hold_timed_out"), P.bTimedOut);
		Held += P.bHeld ? 1 : 0;
		NoReply += P.Status == TEXT("no_reply") ? 1 : 0;
		if (P.Status == TEXT("scored"))
		{
			F->SetNumberField(TEXT("classes"), P.bNative ? 7 : 4);
			F->SetField(TEXT("mask_size"), NumArray({ static_cast<double>(P.MaskW), static_cast<double>(P.MaskH) }));
			F->SetNumberField(TEXT("unmatched_px"), static_cast<double>(P.Unmatched));
			FString Line;
			const TArray<int64> Cm4 = P.bNative ? Collapse(P.Cm, Lut4c, 4) : P.Cm;
			const TSharedPtr<FJsonObject> S = ScoreObject(P.bNative ? &P.Cm : nullptr, Cm4, Line);
			for (const TPair<FString, TSharedPtr<FJsonValue>>& KV : S->Values)
			{
				F->SetField(KV.Key, KV.Value);
			}
			// rows = GT, columns = prediction, row-major
			TArray<TSharedPtr<FJsonValue>> Cm;
			for (int64 V : P.Cm)
			{
				Cm.Add(MakeShared<FJsonValueNumber>(static_cast<double>(V)));
			}
			F->SetArrayField(P.bNative ? TEXT("confusion_7c") : TEXT("confusion_4c_health"), Cm);
			OutLogText += FString::Printf(TEXT(" [f%d %s]"), Pin.Frame, *Line);
		}
		else
		{
			OutLogText += FString::Printf(TEXT(" [f%d %s]"), Pin.Frame, *P.Status);
		}
		if (!P.Note.IsEmpty())
		{
			F->SetStringField(TEXT("note"), P.Note);
		}
		Frames.Add(MakeShared<FJsonValueObject>(F));
	}
	O->SetArrayField(TEXT("gt_frames"), Frames);

	TArray<int64> Pool7, Pool4;
	int32 NNative = 0;
	const int32 Scored = PoolPinScores(Pool7, Pool4, NNative);
	TSharedPtr<FJsonObject> G = MakeShared<FJsonObject>();
	G->SetStringField(TEXT("about"), TEXT("The clip frames that are real Baseline test photos, scored against their 7-class labels placed in frame coordinates (data/checkpoint_clips/gt, tools/prepare_checkpoint_gt.py). pooled = one confusion matrix summed over the scored frames; 7c / 6c_lenient only over frames answered in native classes."));
	G->SetNumberField(TEXT("frames_with_gt"), PinRuns.Num());
	G->SetNumberField(TEXT("frames_scored"), Scored);
	G->SetNumberField(TEXT("frames_scored_7c"), NNative);
	G->SetNumberField(TEXT("frames_held"), Held);
	G->SetNumberField(TEXT("frames_no_reply"), NoReply);
	if (Scored > 0)
	{
		FString Line;
		G->SetObjectField(TEXT("pooled"), ScoreObject(NNative > 0 ? &Pool7 : nullptr, Pool4, Line));
		OutLogText = FString::Printf(TEXT("pooled %d/%d: %s;"), Scored, PinRuns.Num(), *Line) + OutLogText;
	}
	else
	{
		G->SetField(TEXT("pooled"), MakeShared<FJsonValueNull>());
		OutLogText = FString::Printf(TEXT("0/%d scored;"), PinRuns.Num()) + OutLogText;
	}
	O->SetObjectField(TEXT("gt_scores"), G);
}

void UCheckpointVideoComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	if (Phase == EPhase::Idle)
	{
		const AAUVPawn* Pawn = GetPawn();
		if (Pawn && Thresholds.IsValidIndex(NextThreshold) && Pawn->bAutopilot && !Pawn->bAutopilotFinished
			&& Pawn->AutopilotWaypoints.Num() == PlannedRouteNum && RouteProgressCm() >= Thresholds[NextThreshold])
		{
			++NextThreshold;
			Begin(/*bOnDemand=*/false);
		}
		return;
	}

	ULiveSegComponent* Seg = GetSeg();
	if (Seg == nullptr)
	{
		Phase = EPhase::Idle;
		return;
	}
	if (!Seg->bCaptureEnabled)
	{
		return;                                     // a menu is up: the clip waits, like the camera
	}
	if (MapFramesAtFirstReply < 0 && Answered > 0)
	{
		MapFramesAtFirstReply = Seg->MapMetrics.bValid ? Seg->MapMetrics.Frames : -1;
	}

	const FClip& C = Clips[CurClip];
	if (Phase == EPhase::Playing)
	{
		if (PinRuns.IsValidIndex(HoldRun))
		{
			// on a labelled frame: the clip clock stands still until its reply is in
			FPinRun& P = PinRuns[HoldRun];
			HoldTime += DeltaTime;
			if (!P.bReplied && HoldTime < PinHoldSeconds)
			{
				return;
			}
			P.WaitS = HoldTime;
			if (!P.bReplied)
			{
				P.bTimedOut = true;
				UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: no reply to labelled frame %d of %s (frame id %u) within %.1f s - the clip plays on (a late reply still counts)"),
					C.Pins[P.Pin].Frame, *C.Name, P.SentId, PinHoldSeconds);
			}
			HoldRun = INDEX_NONE;
			PlayTime = (C.Pins[P.Pin].Frame + 0.5f) / C.Fps;   // the next frame follows half a frame later
		}

		// real time at the clip's own rate; on a slow game frame the frames in between are skipped,
		// but never a labelled frame: the clip lands on it
		PlayTime += DeltaTime;
		const float Duration = C.Frames / C.Fps;
		int32 Want = FMath::Min(FMath::FloorToInt(PlayTime * C.Fps), C.Frames - 1);
		for (const FPinRun& P : PinRuns)
		{
			const int32 F = C.Pins[P.Pin].Frame;
			if (P.Gt.Num() > 0 && F > ShownIndex && F < Want)
			{
				Want = F;
				break;                                  // Pins are in frame order
			}
		}
		if (Want > ShownIndex)
		{
			ShowFrame(Want);
		}
		if (!bShotTaken && !ShotPrefix.IsEmpty() && PlayTime >= 0.4f * Duration)
		{
			// developer flag -checkpointshot=<file prefix>: one screenshot of each checkpoint view
			bShotTaken = true;
			const FString Shot = FPaths::ConvertRelativePathToFull(FString::Printf(TEXT("%s_cp%d_%s.png"), *ShotPrefix, CurNumber, *C.Name));
			FScreenshotRequest::RequestScreenshot(Shot, /*bInShowUI=*/true, /*bAddFilenameSuffix=*/false);
			UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT: screenshot %s (frame %d/%d, %d answered)"), *Shot, ShownIndex + 1, C.Frames, Answered);
		}
		if (HoldRun == INDEX_NONE && PlayTime >= Duration)
		{
			Phase = EPhase::Draining;
			DrainTime = 0.0f;
		}
		return;
	}

	// Draining: the last frames' replies are still on their way; hold until they are in.
	DrainTime += DeltaTime;
	const bool bAllIn = Seg->bSendOnly || FramesSent == 0 || LastAnsweredId >= Seg->ClipLastId;
	if (bAllIn || DrainTime >= DrainSeconds)
	{
		Finish(bAllIn ? TEXT("clip ended") : TEXT("clip ended, last replies timed out"));
	}
}

void UCheckpointVideoComponent::Finish(const TCHAR* Why)
{
	ULiveSegComponent* Seg = GetSeg();
	AAUVPawn* Pawn = GetPawn();
	const float EndWorldTime = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0f;
	const int32 MapFramesAtEnd = (Seg && Seg->MapMetrics.bValid) ? Seg->MapMetrics.Frames : -1;
	if (Seg)
	{
		Seg->OnClipResult = nullptr;
		Seg->EndClipMode();
	}
	Phase = EPhase::Idle;
	// labelled frames: a reply still outstanding when the clip ends counts as none
	if (PinRuns.IsValidIndex(HoldRun))
	{
		PinRuns[HoldRun].WaitS = HoldTime;
	}
	HoldRun = INDEX_NONE;
	for (FPinRun& P : PinRuns)
	{
		if (P.Status == TEXT("waiting"))
		{
			P.Status = TEXT("no_reply");
		}
	}
	if (!Clips.IsValidIndex(CurClip))
	{
		return;
	}
	const FClip& C = Clips[CurClip];

	const double N = FMath::Max(Answered, 1);
	TSharedPtr<FJsonObject> O = MakeShared<FJsonObject>();
	O->SetNumberField(TEXT("checkpoint"), CurNumber);
	O->SetNumberField(TEXT("of"), CurOf);
	O->SetStringField(TEXT("trigger"), bCurOnDemand ? TEXT("key K") : TEXT("route"));
	O->SetStringField(TEXT("clip"), C.Name);
	O->SetStringField(TEXT("location"), C.Location);
	O->SetStringField(TEXT("pinned_photos"), C.Pinned);
	O->SetNumberField(TEXT("clip_frames"), C.Frames);
	O->SetField(TEXT("fps"), Round4(C.Fps));
	O->SetField(TEXT("frame_size"), NumArray({ static_cast<double>(C.W), static_cast<double>(C.H) }));
	O->SetStringField(TEXT("ended"), Why);
	O->SetField(TEXT("world_time_start_s"), Round4(StartWorldTime));
	O->SetField(TEXT("world_time_end_s"), Round4(EndWorldTime));
	O->SetField(TEXT("auv_location_cm"), NumArray({ StartLocation.X, StartLocation.Y, StartLocation.Z }));
	O->SetNumberField(TEXT("waypoint"), StartWaypoint + 1);
	O->SetField(TEXT("route_progress_m"), Round4(StartProgressCm >= 0.0 ? StartProgressCm / 100.0 : -1.0));
	O->SetNumberField(TEXT("frames_shown"), FramesShown);
	O->SetNumberField(TEXT("frames_sent"), FramesSent);
	O->SetNumberField(TEXT("frames_answered"), Answered);
	O->SetNumberField(TEXT("frames_unreadable"), FailedFrames);
	O->SetStringField(TEXT("detection_display"), Seg ? FReefWatchSettings::DetectModeKey(Seg->GetDetectMode()) : TEXT("-"));
	O->SetStringField(TEXT("mask_source"), Seg ? Seg->SourceLabel() : TEXT("-"));
	O->SetBoolField(TEXT("send_only"), Seg && Seg->bSendOnly);
	TSharedPtr<FJsonObject> Health = MakeShared<FJsonObject>();
	FString HealthTxt;
	for (int32 i = 0; i < 4; ++i)
	{
		const double F = Answered > 0 ? HealthSum[i] / N : 0.0;
		Health->SetField(HealthNames[i], Round4(F));
		HealthTxt += FString::Printf(TEXT(" %s %.3f"), HealthNames[i], F);
	}
	O->SetObjectField(TEXT("mean_class_frac_health"), Health);
	FString NativeTxt;
	if (NativeN > 0)
	{
		TSharedPtr<FJsonObject> Native = MakeShared<FJsonObject>();
		const bool bNames = Seg && Seg->MaskClassNames.Num() == NativeSum.Num();
		for (int32 i = 0; i < NativeSum.Num(); ++i)
		{
			const FString Name = bNames ? Seg->MaskClassNames[i] : FString::Printf(TEXT("CLASS_%d"), i);
			Native->SetField(Name, Round4(NativeSum[i] / NativeN));
			NativeTxt += FString::Printf(TEXT(" %s %.3f"), *Name, NativeSum[i] / NativeN);
		}
		O->SetObjectField(TEXT("mean_class_frac_native"), Native);
		O->SetNumberField(TEXT("native_replies"), NativeN);
	}
	O->SetField(TEXT("mean_max_prob"), Round4(Answered > 0 ? MaxProbSum / N : 0.0));
	O->SetField(TEXT("mean_infer_ms"), Round4(Answered > 0 ? InferMsSum / N : 0.0));
	// MAP_METRICS "frames" as the HUD last saw it: before the clip, at its first reply, after it
	O->SetNumberField(TEXT("map_frames_at_start"), MapFramesAtStart);
	O->SetNumberField(TEXT("map_frames_at_first_reply"), MapFramesAtFirstReply);
	O->SetNumberField(TEXT("map_frames_at_end"), MapFramesAtEnd);
	// the labelled frames' scores against the Baseline GT ("gt_frames", "gt_scores")
	FString ScoreTxt;
	WritePinScores(O, ScoreTxt);

	const FString Tag = bCurOnDemand ? FString::Printf(TEXT("K%d"), CurNumber) : FString::Printf(TEXT("%d/%d"), CurNumber, CurOf);
	UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT %s done (%s): clip %s (%s), world t %.1f -> %.1f s, AUV (%.0f, %.0f, %.0f) cm, frames shown %d/%d, sent %d, answered %d; mean health%s%s%s; mean max-prob %.3f; map frames %d -> %d -> %d; survey resumes"),
		*Tag, Why, *C.Name, *C.Location, StartWorldTime, EndWorldTime, StartLocation.X, StartLocation.Y, StartLocation.Z,
		FramesShown, C.Frames, FramesSent, Answered, *HealthTxt, NativeN > 0 ? TEXT("; mean native") : TEXT(""), *NativeTxt,
		Answered > 0 ? MaxProbSum / N : 0.0, MapFramesAtStart, MapFramesAtFirstReply, MapFramesAtEnd);
	if (!ScoreTxt.IsEmpty())
	{
		UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT %s score vs Baseline labels: %s"), *Tag, *ScoreTxt);
	}
	FString Line;
	const TSharedRef<TJsonWriter<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>> W = TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Line);
	FJsonSerializer::Serialize(O.ToSharedRef(), W);
	UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT_SUMMARY %s"), *Line);

	Summaries.Add(MakeShared<FJsonValueObject>(O));
	WriteSummaryFile();

	if (Pawn)
	{
		if (APlayerController* PC = Cast<APlayerController>(Pawn->GetController()))
		{
			if (AAUVHUD* Hud = Cast<AAUVHUD>(PC->GetHUD()))
			{
				Hud->NotifyToast(Pawn->bAutopilot ? TEXT("VIDEO CHECKPOINT DONE - SURVEY RESUMES") : TEXT("VIDEO CHECKPOINT DONE"));
			}
		}
	}
}

void UCheckpointVideoComponent::WriteSummaryFile()
{
	TSharedPtr<FJsonObject> Root = MakeShared<FJsonObject>();
	Root->SetStringField(TEXT("about"), TEXT("ReefWatch video checkpoints of one simulator run (UCheckpointVideoComponent). Clip frames are sent without a pose and never with RESET_MAP, so they are not added to the health map."));
	Root->SetArrayField(TEXT("checkpoints"), Summaries);
	FString Text;
	const TSharedRef<TJsonWriter<TCHAR, TPrettyJsonPrintPolicy<TCHAR>>> W = TJsonWriterFactory<TCHAR, TPrettyJsonPrintPolicy<TCHAR>>::Create(&Text);
	FJsonSerializer::Serialize(Root.ToSharedRef(), W);
	IFileManager::Get().MakeDirectory(*FPaths::GetPath(SummaryPath), /*Tree=*/true);
	if (FFileHelper::SaveStringToFile(Text, *SummaryPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
	{
		UE_LOG(LogCoralAUV, Log, TEXT("CHECKPOINT: %d summary(ies) -> %s"), Summaries.Num(), *SummaryPath);
	}
	else
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("CHECKPOINT: could not write %s"), *SummaryPath);
	}
}
