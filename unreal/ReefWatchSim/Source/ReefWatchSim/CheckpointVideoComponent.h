// ReefWatchSim.
//
// UCheckpointVideoComponent - "video checkpoints" on the lawnmower survey. At set points along the
// route the AUV holds station, the camera feed is replaced by a short clip of a real reef
// (data/checkpoint_clips, prepared by tools/prepare_checkpoint_clips.py) played at its own frame
// rate, every frame goes to the detection server like a camera frame but without a pose (so the
// health map is untouched), and the survey then carries on where it stopped.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "CheckpointVideoComponent.generated.h"

class AAUVPawn;
class ULiveSegComponent;
struct FSegResultFrame;
class FJsonValue;

UCLASS(ClassGroup = (CoralAUV), meta = (BlueprintSpawnableComponent))
class REEFWATCHSIM_API UCheckpointVideoComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UCheckpointVideoComponent();

	/**
	 * Checkpoints per survey, evenly spaced by route progress over the part of the route the
	 * survey will fly (to the end, or as far as -autosurveylimit lets it get). 0 = none (the K key
	 * still plays a clip on demand). Command line: -checkpoints=N.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Checkpoints", meta = (ClampMin = "0"))
	int32 NumCheckpoints = 3;

	/** Clips folder (manifest.json + frames/), relative to the ReefWatchSim root. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Checkpoints")
	FString ClipsDir = TEXT("data/checkpoint_clips");

	/**
	 * After the last frame, wait at most this long for the replies still in flight before the
	 * survey resumes (the synced client's own deadline is 2 s).
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Checkpoints", meta = (ClampMin = "0.0"))
	float DrainSeconds = 2.5f;

	/**
	 * A clip frame that IS a real labelled Baseline photo (manifest pinned_photos with a "gt" PNG,
	 * tools/prepare_checkpoint_gt.py) is scored against those labels. The clip stops on that frame
	 * until its reply is in, at most this long; then it plays on and the frame counts as "no reply".
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Checkpoints", meta = (ClampMin = "0.0"))
	float PinHoldSeconds = 1.5f;

	/**
	 * The survey has (re)started: place the checkpoints on the route the pawn is flying, from
	 * waypoint StartIndex on. LimitSeconds > 0 (-autosurveylimit) = only the part it can fly in
	 * that time at the pawn's survey speed.
	 */
	void PlanSurvey(int32 StartIndex, float LimitSeconds);

	/** K: play the next clip now; K during a clip ends it early. */
	void TriggerOnDemand();

	/** Drop any clip in progress and the plan (menu "Main menu"). */
	void Cancel();

	/** The AUV must hold station: a clip is playing or its last replies are still due. */
	bool IsHolding() const { return Phase != EPhase::Idle; }

	//~ HUD ---------------------------------------------------------------------------
	/** Banner numbers: checkpoint k of N (N = 0 for an on-demand clip outside a plan). */
	int32 GetCheckpointNumber() const { return CurNumber; }
	int32 GetCheckpointCount() const { return CurOf; }
	bool IsOnDemand() const { return bCurOnDemand; }
	FString GetClipName() const;
	FString GetClipLocation() const;
	/** 1-based index of the frame on screen, and the clip's frame count. */
	int32 GetFrameShown() const { return ShownIndex + 1; }
	int32 GetFrameCount() const;
	int32 GetClipWidth() const;
	int32 GetClipHeight() const;
	float GetClipFps() const;
	int32 GetFramesAnswered() const { return Answered; }
	bool IsDraining() const { return Phase == EPhase::Draining; }
	/** Banner line: the labelled frames' scores so far, or the frame being waited on ("" = no GT). */
	FString GetScoreLine() const;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

public:
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

private:
	struct FClip
	{
		FString Name;
		FString Location;
		FString Verdict;
		FString FramesDir;      // absolute
		FString Pattern;        // "%04d.jpg"
		int32 FirstFrame = 1;
		int32 Frames = 0;
		int32 W = 0;
		int32 H = 0;
		float Fps = 24.0f;
		/** "4164913@0 4164915@192 ..." (pinned Baseline photo id @ clip frame) */
		FString Pinned;
		/** The pinned frames that have ground truth, in frame order. */
		struct FPin
		{
			FString Key;
			FString ImageId;
			int32 Frame = 0;
			FString GtRel;      // as in the manifest ("gt/<clip>_f<frame>.png")
			FString GtPath;     // absolute
		};
		TArray<FPin> Pins;
	};

	/** One labelled frame of the clip playing now: its GT, its request and its score. */
	struct FPinRun
	{
		int32 Pin = 0;                 // index into the clip's Pins
		TArray<uint8> Gt;              // native class ids, 255 = ignore, GtW x GtH
		int32 GtW = 0;
		int32 GtH = 0;
		uint32 SentId = 0;             // request frame id (0 = not sent)
		/** not_reached | gt_unreadable | frame_unreadable | not_sent | send_only | waiting | scored | reply_unusable | no_reply */
		FString Status = TEXT("not_reached");
		bool bReplied = false;         // its reply has been handled (scored or unusable)
		bool bHeld = false;            // the clip stood on this frame for its reply
		bool bTimedOut = false;        // ... and gave up after PinHoldSeconds
		float WaitS = 0.0f;
		bool bNative = false;          // scored in the 7 native classes (else the 4 health classes)
		int32 MaskW = 0;
		int32 MaskH = 0;
		int64 Unmatched = 0;           // labelled pixels whose mask colour is not in the palette
		TArray<int64> Cm;              // 7x7 (native) or 4x4 (health), rows = GT
		FString Note;
	};

	enum class EPhase : uint8 { Idle, Playing, Draining };

	bool LoadManifest();
	void ParseCommandLine();
	AAUVPawn* GetPawn() const;
	ULiveSegComponent* GetSeg() const;
	/** Distance flown along the route so far (cm, horizontal), from the pawn's waypoint index. */
	double RouteProgressCm() const;
	void Begin(bool bOnDemand);
	/** Decode and send clip frame Index; holds the clip if it is a labelled frame. */
	void ShowFrame(int32 Index);
	void Finish(const TCHAR* Why);
	void OnClipReply(const FSegResultFrame& R);
	/** PinRuns index of the labelled frame at clip frame Index, else INDEX_NONE. */
	int32 FindPinRun(int32 Index) const;
	/** The reply to a labelled frame: decode the mask to class ids, accumulate the confusion. */
	void ScorePin(FPinRun& P, const FSegResultFrame& R);
	/** checkpoints.json "gt_frames" / "gt_scores" for the clip that just ended. */
	void WritePinScores(const TSharedPtr<FJsonObject>& O, FString& OutLogText) const;
	/** Summed confusion over the scored labelled frames (7c over those answered in native classes). */
	int32 PoolPinScores(TArray<int64>& Pool7, TArray<int64>& Pool4, int32& OutNative) const;
	void WriteSummaryFile();
	FString FramePath(const FClip& C, int32 Index) const;

	TArray<FClip> Clips;
	/** Indices into Clips, in play order (cycles). */
	TArray<int32> Playlist;
	int32 ClipCounter = 0;
	bool bManifestOk = false;

	// plan (route progress thresholds, cm)
	TArray<double> CumLenCm;
	TArray<double> Thresholds;
	int32 NextThreshold = 0;
	int32 PlannedRouteNum = 0;

	// current checkpoint
	EPhase Phase = EPhase::Idle;
	int32 CurClip = -1;
	int32 CurNumber = 0;
	int32 CurOf = 0;
	bool bCurOnDemand = false;
	int32 OnDemandCount = 0;
	float PlayTime = 0.0f;
	float DrainTime = 0.0f;
	int32 ShownIndex = -1;
	int32 FramesShown = 0;
	int32 FramesSent = 0;
	int32 FailedFrames = 0;
	float StartWorldTime = 0.0f;
	FVector StartLocation = FVector::ZeroVector;
	double StartProgressCm = -1.0;
	int32 StartWaypoint = 0;
	int32 MapFramesAtStart = -1;
	int32 MapFramesAtFirstReply = -1;
	bool bShotTaken = false;

	// replies to this clip's frames
	int32 Answered = 0;
	uint32 LastAnsweredId = 0;
	double HealthSum[4] = { 0.0, 0.0, 0.0, 0.0 };
	TArray<double> NativeSum;
	int32 NativeN = 0;
	double MaxProbSum = 0.0;
	double InferMsSum = 0.0;

	// labelled frames of this clip (ground truth), and the one the clip is held on
	TArray<FPinRun> PinRuns;
	int32 HoldRun = INDEX_NONE;
	float HoldTime = 0.0f;

	// output
	FString SummaryPath;
	TArray<TSharedPtr<FJsonValue>> Summaries;
	FString ShotPrefix;
};
