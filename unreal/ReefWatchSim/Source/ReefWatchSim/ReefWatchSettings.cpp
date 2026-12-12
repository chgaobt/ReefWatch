// ReefWatchSim.

#include "ReefWatchSettings.h"
#include "ReefWatchSim.h"

#include "Dom/JsonObject.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace
{
	const TCHAR* CornerKeys[4] = { TEXT("bottom_left"), TEXT("bottom_right"), TEXT("top_left"), TEXT("top_right") };

	TSharedRef<FJsonObject> ScreenToJson(const FRWScreenSettings& S)
	{
		TSharedRef<FJsonObject> O = MakeShared<FJsonObject>();
		O->SetBoolField(TEXT("enabled"), S.bEnabled);
		O->SetStringField(TEXT("corner"), CornerKeys[static_cast<int32>(S.Corner)]);
		O->SetNumberField(TEXT("size"), S.Size);
		O->SetNumberField(TEXT("opacity"), S.Opacity);
		return O;
	}

	void ScreenFromJson(const TSharedPtr<FJsonObject>& O, FRWScreenSettings& S)
	{
		if (!O.IsValid())
		{
			return;
		}
		bool B = S.bEnabled;
		if (O->TryGetBoolField(TEXT("enabled"), B))
		{
			S.bEnabled = B;
		}
		FString C;
		if (O->TryGetStringField(TEXT("corner"), C))
		{
			for (int32 i = 0; i < 4; ++i)
			{
				if (C.Equals(CornerKeys[i], ESearchCase::IgnoreCase))
				{
					S.Corner = static_cast<ERWCorner>(i);
				}
			}
		}
		double V = 0.0;
		if (O->TryGetNumberField(TEXT("size"), V))
		{
			S.Size = FMath::Clamp(static_cast<float>(V), FRWScreenSettings::MinSize, FRWScreenSettings::MaxSize);
		}
		if (O->TryGetNumberField(TEXT("opacity"), V))
		{
			S.Opacity = FMath::Clamp(static_cast<float>(V), FRWScreenSettings::MinOpacity, 1.0f);
		}
	}
}

void FReefWatchSettings::ResetDefaults()
{
	// Both screens along the bottom edge: the status line owns the top-left corner.
	Camera = FRWScreenSettings();
	Camera.Corner = ERWCorner::BottomLeft;
	Mask = FRWScreenSettings();
	Mask.Corner = ERWCorner::BottomRight;
	bMinimapInset = false;
	Water = TEXT("training");
	DetectMode = ERWDetectMode::Synced;
	bMaskOverlayOnCamera = false;
	MaskClasses = 4;
}

bool FReefWatchSettings::ParseMaskClasses(const FString& Key, int32& Out)
{
	const FString K = Key.TrimStartAndEnd().ToLower();
	if (K == TEXT("4") || K == TEXT("health"))
	{
		Out = 4;
		return true;
	}
	if (K == TEXT("7") || K == TEXT("native") || K == TEXT("classes"))
	{
		Out = 7;
		return true;
	}
	return false;
}

const TCHAR* FReefWatchSettings::MaskClassesLabel(int32 N)
{
	return N == 7 ? TEXT("7 classes") : TEXT("4 health");
}

bool FReefWatchSettings::CommandLineMaskClasses(int32& Out)
{
	FString V;
	if (FParse::Value(FCommandLine::Get(), TEXT("maskclasses="), V) && ParseMaskClasses(V, Out))
	{
		return true;
	}
	if (!V.IsEmpty())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("Settings: -maskclasses=%s is not 4 | 7 - ignored"), *V);
	}
	return false;
}

const TCHAR* FReefWatchSettings::DetectModeKey(ERWDetectMode M)
{
	switch (M)
	{
	case ERWDetectMode::Realtime: return TEXT("realtime");
	case ERWDetectMode::RealtimeMC: return TEXT("realtime_mc");
	default: return TEXT("synced");
	}
}

const TCHAR* FReefWatchSettings::DetectModeLabel(ERWDetectMode M)
{
	switch (M)
	{
	case ERWDetectMode::Realtime: return TEXT("Real time");
	case ERWDetectMode::RealtimeMC: return TEXT("Real time + motion comp.");
	default: return TEXT("Synced");
	}
}

bool FReefWatchSettings::ParseDetectMode(const FString& Key, ERWDetectMode& Out)
{
	const FString K = Key.TrimStartAndEnd().ToLower().Replace(TEXT("-"), TEXT("_"));
	if (K == TEXT("synced") || K == TEXT("sync") || K == TEXT("0"))
	{
		Out = ERWDetectMode::Synced;
		return true;
	}
	if (K == TEXT("realtime") || K == TEXT("real_time") || K == TEXT("rt") || K == TEXT("stream") || K == TEXT("1"))
	{
		Out = ERWDetectMode::Realtime;
		return true;
	}
	if (K == TEXT("realtime_mc") || K == TEXT("real_time_mc") || K == TEXT("mc") || K == TEXT("rt_mc") || K == TEXT("2"))
	{
		Out = ERWDetectMode::RealtimeMC;
		return true;
	}
	return false;
}

bool FReefWatchSettings::CommandLineDetectMode(ERWDetectMode& Out)
{
	FString V;
	if (FParse::Value(FCommandLine::Get(), TEXT("detectmode="), V) && ParseDetectMode(V, Out))
	{
		return true;
	}
	if (!V.IsEmpty())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("Settings: -detectmode=%s is not synced | realtime | realtime_mc - ignored"), *V);
	}
	return false;
}

FString FReefWatchSettings::FilePath()
{
	return FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("ReefWatchSettings.json")));
}

const TCHAR* FReefWatchSettings::CornerName(ERWCorner C)
{
	switch (C)
	{
	case ERWCorner::BottomLeft: return TEXT("bottom-left");
	case ERWCorner::BottomRight: return TEXT("bottom-right");
	case ERWCorner::TopLeft: return TEXT("top-left");
	case ERWCorner::TopRight: return TEXT("top-right");
	default: return TEXT("?");
	}
}

void FReefWatchSettings::Load()
{
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *FilePath()))
	{
		UE_LOG(LogCoralAUV, Log, TEXT("Settings: %s not found - defaults"), *FilePath());
		return;
	}
	TSharedPtr<FJsonObject> Root;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("Settings: %s is not valid JSON - defaults"), *FilePath());
		return;
	}
	const TSharedPtr<FJsonObject>* Obj = nullptr;
	if (Root->TryGetObjectField(TEXT("screen_a_camera"), Obj) && Obj)
	{
		ScreenFromJson(*Obj, Camera);
	}
	if (Root->TryGetObjectField(TEXT("screen_b_mask"), Obj) && Obj)
	{
		ScreenFromJson(*Obj, Mask);
	}
	bool B = bMinimapInset;
	if (Root->TryGetBoolField(TEXT("health_map_inset"), B))
	{
		bMinimapInset = B;
	}
	FString W;
	if (Root->TryGetStringField(TEXT("water"), W) && !W.TrimStartAndEnd().IsEmpty())
	{
		Water = W.TrimStartAndEnd().ToLower();      // validated against the presets when applied
	}
	FString DM;
	if (Root->TryGetStringField(TEXT("detection_display"), DM))
	{
		ParseDetectMode(DM, DetectMode);             // unknown text keeps the default
	}
	bool Ov = bMaskOverlayOnCamera;
	if (Root->TryGetBoolField(TEXT("mask_overlay_on_camera"), Ov))
	{
		bMaskOverlayOnCamera = Ov;
	}
	double MC = 0.0;
	if (Root->TryGetNumberField(TEXT("mask_classes"), MC))
	{
		MaskClasses = (FMath::RoundToInt(MC) == 7) ? 7 : 4;
	}
	UE_LOG(LogCoralAUV, Log, TEXT("Settings: loaded %s (A %s %.2f, B %s %.2f, inset %d, water %s, detection display %s, mask classes %d)"), *FilePath(),
		CornerName(Camera.Corner), Camera.Size, CornerName(Mask.Corner), Mask.Size, bMinimapInset ? 1 : 0, *Water,
		DetectModeKey(DetectMode), MaskClasses);
}

bool FReefWatchSettings::Save() const
{
	TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>();
	Root->SetObjectField(TEXT("screen_a_camera"), ScreenToJson(Camera));
	Root->SetObjectField(TEXT("screen_b_mask"), ScreenToJson(Mask));
	Root->SetBoolField(TEXT("health_map_inset"), bMinimapInset);
	Root->SetStringField(TEXT("water"), Water);
	Root->SetStringField(TEXT("detection_display"), DetectModeKey(DetectMode));
	Root->SetBoolField(TEXT("mask_overlay_on_camera"), bMaskOverlayOnCamera);
	Root->SetNumberField(TEXT("mask_classes"), MaskClasses);
	FString Text;
	const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&Text);
	if (!FJsonSerializer::Serialize(Root, Writer) || !FFileHelper::SaveStringToFile(Text, *FilePath()))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("Settings: could not write %s"), *FilePath());
		return false;
	}
	UE_LOG(LogCoralAUV, Log, TEXT("Settings: saved %s"), *FilePath());
	return true;
}

FReefWatchSettings& FReefWatchSettings::Get()
{
	static FReefWatchSettings Instance;
	static bool bLoaded = false;
	if (!bLoaded)
	{
		bLoaded = true;
		Instance.Load();
	}
	return Instance;
}
