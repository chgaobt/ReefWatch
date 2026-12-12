// ReefWatchSim.
//
// FReefWatchWater - the underwater "water look" presets and their runtime switch.
//
// The look is the post-process material M_UW_ImageFormation (on PPV_Underwater), driven entirely by
// the Material Parameter Collection /Game/Underwater/MPC_Water, plus three actors: UnderwaterFog,
// MarineSnow and OceanSurface. A preset is a full set of MPC scalar/vector values plus the
// visibility (and, for the fog, the colour/density) of those actors. Applying one writes the
// world's MPC *instance* (UKismetMaterialLibrary::Set*ParameterValue), never the asset defaults.
// One PPV drives every camera, so the player view and the model's SegCapture always share the look.
//
// Presets are read from <ReefWatchSim>/data/water/water_presets.json (written by
// tools/water/make_presets.py from the fit, docs/WATER_LOOK.md); if that file is missing or
// unreadable a built-in copy of the same values is used and the log says so.
//
// The menu offers four: training (default), tabuhan, clear, off. Choice order: the command line
// (-water=<key>) for that run, else Saved/ReefWatchSettings.json ("water"), else "training".

#pragma once

#include "CoreMinimal.h"

class UWorld;

struct FRWWaterPreset
{
	FString Key;
	/** Menu button text, e.g. "Training-matched". */
	FString Label;
	/** One line under the buttons in the Settings page. */
	FString Detail;
	/** 4-bit id carried in CSG2 request flags bits 8..11 (PROTOCOL.md): 1..4 = the menu presets, 15 = other. */
	uint8 WireId = 15;

	TMap<FName, float> Scalars;
	TMap<FName, FLinearColor> Vectors;

	bool bPostProcess = true;
	bool bFog = true;
	bool bSnow = true;
	bool bSurface = true;

	/** Optional fog colour/density (only applied when bHasFogSettings). */
	bool bHasFogSettings = false;
	float FogDensity = 0.12f;
	float FogHeightFalloff = 0.02f;
	float FogMaxOpacity = 0.85f;
	FLinearColor FogInscattering = FLinearColor(0.066f, 0.202f, 0.171f);
	FLinearColor FogDirectionalInscattering = FLinearColor(0.1f, 0.3f, 0.26f);
	FColor FogVolumetricAlbedo = FColor(45, 130, 120);
	float FogVolumetricExtinction = 0.5f;
};

class REEFWATCHSIM_API FReefWatchWater
{
public:
	/** The keys the Settings menu shows, in button order. */
	static const TArray<FString>& MenuKeys();
	static const FString& DefaultKey();

	/** Preset by key (case-insensitive), or null. */
	static const FRWWaterPreset* Find(const FString& Key);
	/** Canonical key if Key names a preset ("Training", "training_matched" -> "training"), else empty. */
	static FString Canonical(const FString& Key);

	/** -water=<key> on the command line, canonicalised, or empty. */
	static FString CommandLineKey();

	/** The key the reef map starts with: -water=, else the saved setting, else the default. */
	static FString StartupKey(FString* OutSource = nullptr);

	/** Apply the startup preset to this world (AAUVGameMode::BeginPlay). */
	static void ApplyStartup(UWorld* World);

	/**
	 * Apply a preset to this world: every MPC parameter the preset lists, the PPV, and the fog /
	 * snow / surface actors. Logs "WATER: ..." with Why. Returns false for an unknown key.
	 */
	static bool Apply(UWorld* World, const FString& Key, const TCHAR* Why);

	/** Set one MPC parameter live (console RWWaterParam). Three values = vector, one = scalar. */
	static bool SetParam(UWorld* World, const FName& Name, const TArray<float>& Values);

	/** The key last applied in this process (empty before the first Apply). */
	static FString ActiveKey();
	/** Its CSG2 wire id (0 = nothing applied yet). Read on the game thread when a frame is stamped. */
	static uint8 ActiveWireId();

	/** Where presets were loaded from ("<path>" or "built-in"). */
	static FString Source();
	/** Re-read the preset file (or -waterpresets=<file>). */
	static void Reload();
	static FString PresetFilePath();

private:
	static void EnsureLoaded();
};
