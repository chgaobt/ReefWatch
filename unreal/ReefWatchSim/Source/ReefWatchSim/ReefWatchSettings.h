// ReefWatchSim.
//
// FReefWatchSettings - the player's choices (the two small HUD screens, the health-map inset and
// the water look), edited in the Settings menu and kept between sessions in
// Saved/ReefWatchSettings.json.
// One process-wide instance (Get()), shared by the HUD and the menus in every map.

#pragma once

#include "CoreMinimal.h"

/** Screen corner a HUD screen is anchored to. */
enum class ERWCorner : uint8
{
	BottomLeft = 0,
	BottomRight = 1,
	TopLeft = 2,
	TopRight = 3
};

/**
 * How the detector's masks are shown ("Detection display" on the Settings page,
 * -detectmode=synced|realtime|realtime_mc for one run). docs/PROTOCOL.md "Streaming replies".
 */
enum class ERWDetectMode : uint8
{
	/** One request in flight; screen A shows the exact frame the mask came from. */
	Synced = 0,
	/** Stream at camera rate (STREAM_REPLIES); the newest mask over the live view, with its age. */
	Realtime = 1,
	/** As Realtime, the old mask reprojected to the live camera pose (reef-plane homography). */
	RealtimeMC = 2
};

/** One small HUD screen (A = camera view, B = model mask). */
struct FRWScreenSettings
{
	bool bEnabled = true;
	ERWCorner Corner = ERWCorner::BottomLeft;
	/** Width as a fraction of the screen width (16:9 image, so height = width * 9/16). */
	float Size = 0.28f;
	/** 0.2 .. 1.0; applies to the image and its label strips. */
	float Opacity = 1.0f;

	static constexpr float MinSize = 0.12f;
	static constexpr float MaxSize = 0.50f;
	static constexpr float MinOpacity = 0.20f;
};

struct REEFWATCHSIM_API FReefWatchSettings
{
	/** Screen A: the raw perception-camera frame (what is sent to the model). */
	FRWScreenSettings Camera;
	/** Screen B: the model's class mask, colour-coded. */
	FRWScreenSettings Mask;
	/** The small bottom-left health-map inset (H). The full view (Tab) is always available. */
	bool bMinimapInset = false;
	/**
	 * Water look preset key (FReefWatchWater: training | tabuhan | clear | off). Applies to the
	 * player view and the model camera alike. -water=<key> overrides it for one run without
	 * changing this value.
	 */
	FString Water = TEXT("training");
	/**
	 * Detection display (synced | realtime | realtime_mc). -detectmode=<key> overrides it for
	 * one run without changing this value.
	 */
	ERWDetectMode DetectMode = ERWDetectMode::Synced;
	/** Synced only: also draw the mask over screen A (the same frame, so it lines up). */
	bool bMaskOverlayOnCamera = false;
	/**
	 * Mask classes (4 | 7): the mask, legend, class bar and percentages in the 4 health classes or
	 * in the model's 7 native classes (WANT_NATIVE_CLASSES, docs/PROTOCOL.md). The health map is
	 * always 4-class. -maskclasses=4|7 overrides it for one run without changing this value.
	 */
	int32 MaskClasses = 4;

	FReefWatchSettings() { ResetDefaults(); }

	void ResetDefaults();
	/** Read Saved/ReefWatchSettings.json (missing or bad values keep their defaults). */
	void Load();
	/** Write Saved/ReefWatchSettings.json. */
	bool Save() const;

	static FString FilePath();
	static const TCHAR* CornerName(ERWCorner C);

	/** synced | realtime | realtime_mc */
	static const TCHAR* DetectModeKey(ERWDetectMode M);
	/** "Synced" | "Real time" | "Real time + motion comp." */
	static const TCHAR* DetectModeLabel(ERWDetectMode M);
	/** Key (or a few aliases: sync, rt, mc, ...) -> mode. False if not recognised. */
	static bool ParseDetectMode(const FString& Key, ERWDetectMode& Out);
	/** -detectmode=<key> if given and valid. */
	static bool CommandLineDetectMode(ERWDetectMode& Out);

	/** "4" / "health" -> 4, "7" / "native" -> 7. False if not recognised. */
	static bool ParseMaskClasses(const FString& Key, int32& Out);
	/** "4 health" | "7 classes" */
	static const TCHAR* MaskClassesLabel(int32 N);
	/** -maskclasses=4|7 if given and valid. */
	static bool CommandLineMaskClasses(int32& Out);

	/** The shared instance, loaded from disk on first use. */
	static FReefWatchSettings& Get();
};
