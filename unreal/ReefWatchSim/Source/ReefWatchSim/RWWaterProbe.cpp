// ReefWatchSim.

#include "RWWaterProbe.h"
#include "AUVPawn.h"
#include "LiveSegComponent.h"
#include "ReefWatchSim.h"
#include "ReefWatchWater.h"

#include "Camera/CameraComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Dom/JsonObject.h"
#include "Engine/Engine.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/HUD.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "ImageUtils.h"
#include "Kismet/GameplayStatics.h"
#include "Kismet/KismetSystemLibrary.h"
#include "LCCActorBase.h"
#include "LCCComponentBase.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "UnrealClient.h"

namespace
{
	FString ResolveRoot(const FString& P)
	{
		if (FPaths::IsRelative(P))
		{
			return FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectDir(), TEXT(".."), TEXT(".."), P));
		}
		return P;
	}
}

ARWWaterProbe::ARWWaterProbe()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PostPhysics;      // after the pawn's own (pre-physics) tick
	PrimaryActorTick.bTickEvenWhenPaused = true;
}

void ARWWaterProbe::SpawnIfRequested(UWorld* World)
{
	FString Dir;
	if (World == nullptr || !FParse::Value(FCommandLine::Get(), TEXT("-waterprobe="), Dir) || Dir.IsEmpty())
	{
		return;
	}
	FActorSpawnParameters Params;
	Params.ObjectFlags |= RF_Transient;
	ARWWaterProbe* Probe = World->SpawnActor<ARWWaterProbe>(ARWWaterProbe::StaticClass(), FTransform::Identity, Params);
	if (Probe)
	{
		Probe->OutDir = ResolveRoot(Dir);
		UE_LOG(LogCoralAUV, Log, TEXT("WATERPROBE: armed, output %s"), *Probe->OutDir);
	}
}

bool ARWWaterProbe::Init()
{
	const TCHAR* Cmd = FCommandLine::Get();
	FString PosesFile;
	if (!FParse::Value(Cmd, TEXT("-waterprobeposes="), PosesFile))
	{
		PosesFile = TEXT("tools/water/probe_poses.json");
	}
	PosesFile = ResolveRoot(PosesFile);
	FString Text;
	TSharedPtr<FJsonObject> Root;
	if (!FFileHelper::LoadFileToString(Text, *PosesFile)
		|| !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		UE_LOG(LogCoralAUV, Error, TEXT("WATERPROBE: cannot read poses %s"), *PosesFile);
		return false;
	}
	const TArray<TSharedPtr<FJsonValue>>* Arr = nullptr;
	if (Root->TryGetArrayField(TEXT("poses"), Arr) && Arr)
	{
		for (const TSharedPtr<FJsonValue>& V : *Arr)
		{
			const TSharedPtr<FJsonObject> O = V->AsObject();
			if (!O.IsValid())
			{
				continue;
			}
			FPose P;
			P.Name = O->GetStringField(TEXT("name"));
			const TArray<TSharedPtr<FJsonValue>> L = O->GetArrayField(TEXT("loc"));
			const TArray<TSharedPtr<FJsonValue>> R = O->GetArrayField(TEXT("rot"));
			if (L.Num() < 3 || R.Num() < 2)
			{
				continue;
			}
			P.Loc = FVector(L[0]->AsNumber(), L[1]->AsNumber(), L[2]->AsNumber());
			P.Rot = FRotator(R[0]->AsNumber(), R[1]->AsNumber(), 0.0);
			Poses.Add(P);
		}
	}
	FString PresetList;
	if (FParse::Value(Cmd, TEXT("-waterprobepresets="), PresetList, false))
	{
		PresetList.ParseIntoArray(PresetKeys, TEXT(","), true);
	}
	else
	{
		PresetKeys = FReefWatchWater::MenuKeys();
	}
	for (int32 i = PresetKeys.Num() - 1; i >= 0; --i)
	{
		PresetKeys[i] = PresetKeys[i].TrimStartAndEnd().ToLower();
		if (FReefWatchWater::Find(PresetKeys[i]) == nullptr)
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("WATERPROBE: preset '%s' unknown - skipped"), *PresetKeys[i]);
			PresetKeys.RemoveAt(i);
		}
	}
	bShots = FParse::Param(Cmd, TEXT("waterprobeshots"));
	bQuit = !FParse::Param(Cmd, TEXT("waterprobestay"));
	if (Poses.Num() == 0 || FReefWatchWater::Find(TEXT("off")) == nullptr)
	{
		UE_LOG(LogCoralAUV, Error, TEXT("WATERPROBE: no poses in %s or no 'off' preset"), *PosesFile);
		return false;
	}

	// The base capture (HDR scene colour + depth) is always taken with the water OFF so the HDR is
	// the bare splat colour J; the LDR frame of every requested preset follows at the same pose.
	for (int32 i = 0; i < Poses.Num(); ++i)
	{
		Steps.Add({ EStep::Move, i, FString(), 0.0f });
		Steps.Add({ EStep::Apply, i, TEXT("off"), 0.0f });
		Steps.Add({ EStep::Settle, i, FString(), 3.0f });     // LCC streaming refines the splats after a jump
		Steps.Add({ EStep::CaptureBase, i, TEXT("off"), 0.0f });
		for (const FString& K : PresetKeys)
		{
			if (K != TEXT("off"))
			{
				Steps.Add({ EStep::Apply, i, K, 0.0f });
				Steps.Add({ EStep::Settle, i, FString(), 0.4f });
				Steps.Add({ EStep::CaptureLdr, i, K, 0.0f });
			}
			if (bShots)
			{
				if (K == TEXT("off"))
				{
					Steps.Add({ EStep::Apply, i, K, 0.0f });
					Steps.Add({ EStep::Settle, i, FString(), 0.4f });
				}
				Steps.Add({ EStep::Shot, i, K, 0.0f });
			}
		}
	}
	IFileManager::Get().MakeDirectory(*OutDir, true);
	UE_LOG(LogCoralAUV, Log, TEXT("WATERPROBE: %d poses x presets [%s], %d steps, shots %d"), Poses.Num(),
		*FString::Join(PresetKeys, TEXT(",")), Steps.Num(), bShots ? 1 : 0);
	return true;
}

UTextureRenderTarget2D* ARWWaterProbe::MakeRT(int32 Format)
{
	UTextureRenderTarget2D* RT = NewObject<UTextureRenderTarget2D>(this);
	RT->RenderTargetFormat = static_cast<ETextureRenderTargetFormat>(Format);
	RT->ClearColor = FLinearColor::Black;
	RT->bAutoGenerateMips = false;
	RT->InitAutoFormat(Width, Height);
	RT->UpdateResourceImmediate(true);
	return RT;
}

USceneCaptureComponent2D* ARWWaterProbe::MakeCapture(int32 Source, UTextureRenderTarget2D* RT)
{
	USceneCaptureComponent2D* C = NewObject<USceneCaptureComponent2D>(Pawn);
	C->SetupAttachment(Pawn->SegCapture);
	C->SetRelativeTransform(FTransform::Identity);
	C->CaptureSource = static_cast<ESceneCaptureSource>(Source);
	C->bCaptureEveryFrame = false;
	C->bCaptureOnMovement = false;
	C->bAlwaysPersistRenderingState = true;
	C->PrimitiveRenderMode = Pawn->SegCapture->PrimitiveRenderMode;
	C->TextureTarget = RT;
	C->RegisterComponent();
	return C;
}

bool ARWWaterProbe::SetupCaptures()
{
	for (TActorIterator<AAUVPawn> It(GetWorld()); It; ++It)
	{
		Pawn = *It;
		break;
	}
	if (Pawn == nullptr || Pawn->SegCapture == nullptr)
	{
		return false;
	}
	if (ULiveSegComponent* Seg = Pawn->GetLiveSeg())
	{
		Width = Seg->CaptureWidth;
		Height = Seg->CaptureHeight;
	}
	LdrRT = MakeRT(RTF_RGBA8);                         // = ULiveSegComponent's CaptureRT (bRenderTargetSRGB false)
	HdrRT = MakeRT(RTF_RGBA32f);
	DepthRT = MakeRT(RTF_R32f);
	LdrCapture = MakeCapture(SCS_FinalColorLDR, LdrRT);
	HdrCapture = MakeCapture(SCS_SceneColorHDR, HdrRT);
	DepthCapture = MakeCapture(SCS_SceneDepth, DepthRT);
	return true;
}

void ARWWaterProbe::SyncCaptureSettings()
{
	// Exactly what ULiveSegComponent::DoCapture does before CaptureScene(): FOV and post-process
	// from the perception camera, then the capture exposure bias on top.
	USceneCaptureComponent2D* Src = Pawn->SegCapture;
	ULiveSegComponent* Seg = Pawn->GetLiveSeg();
	for (USceneCaptureComponent2D* C : { LdrCapture.Get(), HdrCapture.Get(), DepthCapture.Get() })
	{
		C->FOVAngle = Pawn->PerceptionCamera ? Pawn->PerceptionCamera->FieldOfView : Src->FOVAngle;
		C->ShowFlags = Src->ShowFlags;
		C->HiddenActors = Src->HiddenActors;
		C->PostProcessSettings = Pawn->PerceptionCamera ? Pawn->PerceptionCamera->PostProcessSettings : Src->PostProcessSettings;
		C->PostProcessBlendWeight = 1.0f;
		if (Seg && Seg->bOverrideCaptureExposureBias)
		{
			C->PostProcessSettings.bOverride_AutoExposureBias = true;
			C->PostProcessSettings.AutoExposureBias = Seg->CaptureExposureBias;
		}
	}
}

void ARWWaterProbe::HoldPose()
{
	if (Pawn && Poses.IsValidIndex(CurrentPose))
	{
		Pawn->SetActorLocationAndRotation(Poses[CurrentPose].Loc, Poses[CurrentPose].Rot, false, nullptr, ETeleportType::TeleportPhysics);
		Pawn->CurrentVelocity = FVector::ZeroVector;
		if (APlayerController* PC = Cast<APlayerController>(Pawn->GetController()))
		{
			PC->SetControlRotation(Poses[CurrentPose].Rot);
		}
	}
}

bool ARWWaterProbe::SaveLdr(const FString& Path)
{
	FTextureRenderTargetResource* R = LdrRT->GameThread_GetRenderTargetResource();
	TArray<FColor> Px;
	if (R == nullptr || !R->ReadPixels(Px) || Px.Num() != Width * Height)
	{
		return false;
	}
	for (FColor& C : Px)
	{
		C.A = 255;
	}
	TArray64<uint8> Png;
	FImageUtils::PNGCompressImageArray(Width, Height, TArrayView64<const FColor>(Px.GetData(), Px.Num()), Png);
	Files.Add(FPaths::GetCleanFilename(Path));
	return FFileHelper::SaveArrayToFile(Png, *Path);
}

bool ARWWaterProbe::SaveFloat(UTextureRenderTarget2D* RT, int32 Channels, const FString& Path)
{
	FTextureRenderTargetResource* R = RT->GameThread_GetRenderTargetResource();
	TArray<FLinearColor> Px;
	if (R == nullptr || !R->ReadLinearColorPixels(Px) || Px.Num() != Width * Height)
	{
		return false;
	}
	TArray<float> Out;
	Out.SetNumUninitialized(Px.Num() * Channels);
	for (int32 i = 0; i < Px.Num(); ++i)
	{
		const FLinearColor& C = Px[i];
		Out[i * Channels + 0] = C.R;
		if (Channels > 1) { Out[i * Channels + 1] = C.G; }
		if (Channels > 2) { Out[i * Channels + 2] = C.B; }
		if (Channels > 3) { Out[i * Channels + 3] = C.A; }
	}
	Files.Add(FPaths::GetCleanFilename(Path));
	return FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Out.GetData()), Out.Num() * sizeof(float)), *Path);
}

void ARWWaterProbe::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (bFinished)
	{
		return;
	}
	if (!bStarted)
	{
		WaitTime += DeltaSeconds;
		int32 Total = 0, Loaded = 0;
		for (TActorIterator<ALCCActorBase> It(GetWorld()); It; ++It)
		{
			++Total;
			if (ULCCComponentBase* Comp = It->GetLCCComponent())
			{
				Loaded += Comp->CheckIfLoaded() ? 1 : 0;
			}
		}
		const bool bReady = (Total == 0 || Loaded == Total) && WaitTime > 4.0f;
		if (!bReady && WaitTime < 180.0f)
		{
			return;
		}
		bStarted = true;
		OriginalWater = FReefWatchWater::ActiveKey();
		if (!SetupCaptures() || !Init())
		{
			UE_LOG(LogCoralAUV, Error, TEXT("WATERPROBE: setup failed"));
			bFinished = true;
			return;
		}
		if (ULiveSegComponent* Seg = Pawn->GetLiveSeg())
		{
			Seg->bCaptureEnabled = false;               // the probe owns the camera while it runs
		}
		Pawn->StopAutopilot();
		if (APlayerController* PC = Cast<APlayerController>(Pawn->GetController()))
		{
			if (PC->GetHUD())
			{
				PC->GetHUD()->bShowHUD = false;
			}
		}
		UE_LOG(LogCoralAUV, Log, TEXT("WATERPROBE: start after %.1f s (tiles %d/%d)"), WaitTime, Loaded, Total);
		StepIndex = 0;
		StepTime = 0.0f;
		StepTicks = 0;
	}

	HoldPose();
	if (!Steps.IsValidIndex(StepIndex))
	{
		Finish();
		return;
	}
	const FStep& S = Steps[StepIndex];
	StepTime += DeltaSeconds;
	bool bDone = true;
	const FString Base = Poses.IsValidIndex(S.Pose) ? FPaths::Combine(OutDir, Poses[S.Pose].Name) : OutDir;
	switch (S.Kind)
	{
	case EStep::Move:
		CurrentPose = S.Pose;
		HoldPose();
		break;
	case EStep::Settle:
		bDone = StepTime >= S.Seconds;
		break;
	case EStep::Apply:
		FReefWatchWater::Apply(GetWorld(), S.Preset, TEXT("water probe"));
		break;
	case EStep::CaptureBase:
	case EStep::CaptureLdr:
	{
		// four consecutive captures (one per frame) so any temporal history has converged, then read
		SyncCaptureSettings();
		LdrCapture->CaptureScene();
		if (S.Kind == EStep::CaptureBase)
		{
			HdrCapture->CaptureScene();
			DepthCapture->CaptureScene();
		}
		bDone = (++StepTicks >= 4);
		if (bDone)
		{
			bool bOk = SaveLdr(Base + TEXT("_") + S.Preset + TEXT(".png"));
			if (S.Kind == EStep::CaptureBase)
			{
				bOk &= SaveFloat(HdrRT, 4, Base + TEXT("_hdr.f32"));
				bOk &= SaveFloat(DepthRT, 1, Base + TEXT("_depth.f32"));
				TSharedRef<FJsonObject> Rec = MakeShared<FJsonObject>();
				const FVector L = Pawn->SegCapture->GetComponentLocation();
				const FRotator R = Pawn->SegCapture->GetComponentRotation();
				Rec->SetStringField(TEXT("name"), Poses[S.Pose].Name);
				Rec->SetArrayField(TEXT("cam_loc"), { MakeShared<FJsonValueNumber>(L.X), MakeShared<FJsonValueNumber>(L.Y), MakeShared<FJsonValueNumber>(L.Z) });
				Rec->SetArrayField(TEXT("cam_rot_pyr"), { MakeShared<FJsonValueNumber>(R.Pitch), MakeShared<FJsonValueNumber>(R.Yaw), MakeShared<FJsonValueNumber>(R.Roll) });
				Rec->SetNumberField(TEXT("fov_h_deg"), LdrCapture->FOVAngle);
				PoseRecords.Add(MakeShared<FJsonValueObject>(Rec));
			}
			UE_LOG(LogCoralAUV, Log, TEXT("WATERPROBE: %s %s %s"), *Poses[S.Pose].Name, *S.Preset, bOk ? TEXT("saved") : TEXT("FAILED"));
		}
		break;
	}
	case EStep::Shot:
		if (StepTicks == 0)
		{
			const FString Path = Base + TEXT("_") + S.Preset + TEXT("_view.png");
			FScreenshotRequest::RequestScreenshot(Path, false, false);
			Files.Add(FPaths::GetCleanFilename(Path));
		}
		bDone = (++StepTicks >= 4);
		break;
	}
	if (bDone)
	{
		++StepIndex;
		StepTime = 0.0f;
		StepTicks = 0;
	}
}

void ARWWaterProbe::Finish()
{
	bFinished = true;
	TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>();
	Root->SetNumberField(TEXT("width"), Width);
	Root->SetNumberField(TEXT("height"), Height);
	TArray<TSharedPtr<FJsonValue>> Keys;
	for (const FString& K : PresetKeys)
	{
		Keys.Add(MakeShared<FJsonValueString>(K));
	}
	Root->SetArrayField(TEXT("presets"), Keys);
	Root->SetStringField(TEXT("preset_source"), FReefWatchWater::Source());
	Root->SetArrayField(TEXT("poses"), PoseRecords);
	if (ULiveSegComponent* Seg = Pawn ? Pawn->GetLiveSeg() : nullptr)
	{
		Root->SetNumberField(TEXT("capture_exposure_bias"), Seg->bOverrideCaptureExposureBias ? Seg->CaptureExposureBias : 0.0f);
	}
	Root->SetStringField(TEXT("formats"), TEXT("<pose>_hdr.f32: HxWx4 float32 linear scene colour (water off); <pose>_depth.f32: HxW float32 scene depth cm; <pose>_<preset>.png: final LDR RGB8 as sent to the model"));
	FString Text;
	FJsonSerializer::Serialize(Root, TJsonWriterFactory<>::Create(&Text));
	FFileHelper::SaveStringToFile(Text, *FPaths::Combine(OutDir, TEXT("probe.json")));
	UE_LOG(LogCoralAUV, Log, TEXT("WATERPROBE: done, %d files in %s"), Files.Num(), *OutDir);
	if (!OriginalWater.IsEmpty())
	{
		FReefWatchWater::Apply(GetWorld(), OriginalWater, TEXT("water probe done"));
	}
	if (bQuit)
	{
		UKismetSystemLibrary::QuitGame(this, nullptr, EQuitPreference::Quit, false);
	}
}
