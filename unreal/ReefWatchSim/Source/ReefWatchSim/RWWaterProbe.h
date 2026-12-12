// ReefWatchSim.
//
// ARWWaterProbe - developer tool for the water-look fit (docs/WATER_LOOK.md). Not part of normal play:
// it only exists when the game is started with -waterprobe=<dir>.
//
// After every splat tile reports loaded it flies the AUV to each pose of -waterprobeposes=<json>
// ({"poses": [{"name": "...", "loc": [x, y, z], "rot": [pitch, yaw]}]}, pawn actor poses, world cm /
// degrees), holds it there and, from the SegCapture viewpoint (same FOV, post-process and 0.70 EV
// capture bias as ULiveSegComponent), writes:
//   <name>_hdr.f32     640x360x4 float32 linear scene colour, water OFF (SCS_SceneColorHDR = the
//                      material's SceneCol input J)
//   <name>_depth.f32   640x360 float32 scene depth, cm (SCS_SceneDepth)
//   <name>_<preset>.png 640x360 RGB8 final LDR frame = exactly what the model is sent, per preset
//   <name>_<preset>_view.png  the player's screen (only with -waterprobeshots)
// for every preset of -waterprobepresets=off,tabuhan,clear,... (default: the four menu presets), then
// probe.json (actual SegCapture poses, sizes, presets) and quits.
//
//   UnrealEditor.exe <uproject> /Game/Maps/LVL_ReefWatch_AUV -game -nomenu
//       -waterprobe=out\water_fit\probe -waterprobeposes=tools\water\probe_poses.json

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "RWWaterProbe.generated.h"

class AAUVPawn;
class USceneCaptureComponent2D;
class UTextureRenderTarget2D;

UCLASS(NotPlaceable, Transient)
class REEFWATCHSIM_API ARWWaterProbe : public AActor
{
	GENERATED_BODY()

public:
	ARWWaterProbe();

	/** Spawns the probe when -waterprobe=<dir> is on the command line. */
	static void SpawnIfRequested(UWorld* World);

	virtual void Tick(float DeltaSeconds) override;

private:
	struct FPose
	{
		FString Name;
		FVector Loc = FVector::ZeroVector;
		FRotator Rot = FRotator::ZeroRotator;
	};
	enum class EStep : uint8 { Move, Settle, Apply, CaptureBase, CaptureLdr, Shot };
	struct FStep
	{
		EStep Kind = EStep::Settle;
		int32 Pose = 0;
		FString Preset;
		float Seconds = 0.0f;
	};

	bool Init();
	bool SetupCaptures();
	UTextureRenderTarget2D* MakeRT(int32 Format);
	USceneCaptureComponent2D* MakeCapture(int32 Source, UTextureRenderTarget2D* RT);
	void SyncCaptureSettings();
	void HoldPose();
	bool SaveLdr(const FString& Path);
	bool SaveFloat(UTextureRenderTarget2D* RT, int32 Channels, const FString& Path);
	void Finish();

	FString OutDir;
	TArray<FPose> Poses;
	TArray<FString> PresetKeys;
	bool bShots = false;
	bool bQuit = true;

	TArray<FStep> Steps;
	int32 StepIndex = -1;
	float StepTime = 0.0f;
	int32 StepTicks = 0;
	float WaitTime = 0.0f;
	bool bStarted = false;
	bool bFinished = false;
	int32 CurrentPose = -1;
	FString OriginalWater;

	int32 Width = 640;
	int32 Height = 360;

	UPROPERTY() TObjectPtr<AAUVPawn> Pawn;
	UPROPERTY() TObjectPtr<USceneCaptureComponent2D> LdrCapture;
	UPROPERTY() TObjectPtr<USceneCaptureComponent2D> HdrCapture;
	UPROPERTY() TObjectPtr<USceneCaptureComponent2D> DepthCapture;
	UPROPERTY() TObjectPtr<UTextureRenderTarget2D> LdrRT;
	UPROPERTY() TObjectPtr<UTextureRenderTarget2D> HdrRT;
	UPROPERTY() TObjectPtr<UTextureRenderTarget2D> DepthRT;

	TArray<TSharedPtr<class FJsonValue>> PoseRecords;
	TArray<FString> Files;
};
