// ReefWatchSim.
//
// The game's menus, in plain Slate (no UMG assets: everything is built in C++):
//   SRWMenu          one full-viewport widget with four pages - start screen, loading screen,
//                    pause menu (with the controls) and settings (HUD screens, health map,
//                    water look).
//                    AAUVPlayerController owns it and decides which page shows.
//   SRWLoadingSplash the loading screen the MoviePlayer shows while LoadMap blocks the game
//                    thread (menu map -> reef). Runs on the Slate loading thread: no UObjects.

#pragma once

#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/DeclarativeSyntaxSupport.h"
#include "ReefWatchSettings.h"

struct FRWScreenSettings;

enum class ERWMenuPage : uint8
{
	Start = 0,
	Loading = 1,
	Pause = 2,
	Settings = 3
};

/** What the menu asks of its owner. Every member must be set. */
struct FRWMenuCallbacks
{
	TFunction<void(bool /*bAutoSurvey*/)> Start;
	TFunction<void()> OpenSettings;
	TFunction<void()> Back;             // settings -> the page it was opened from
	TFunction<void()> Resume;
	TFunction<void()> MainMenu;
	TFunction<void()> Quit;
	TFunction<void()> HealthMap;        // open the full health-map view
	TFunction<void()> Escape;
	TFunction<void()> SettingsChanged;  // a value moved (saved on Back)
	TFunction<void()> ResetSettings;
	TFunction<void(const FString& /*Key*/)> WaterChanged;   // a water-look button (applied live, saved)
	TFunction<FString()> ActiveWater;   // the preset in effect now (may be a -water= override)
	TFunction<void(ERWDetectMode)> DetectModeChanged;   // a Detection display button (applied live, saved)
	TFunction<ERWDetectMode()> ActiveDetectMode;        // the display in effect now (may be a -detectmode= override)
	TFunction<void(int32)> MaskClassesChanged;          // a Mask classes button, 4 | 7 (applied live, saved)
	TFunction<int32()> ActiveMaskClasses;               // the mask classes in effect now (may be a -maskclasses= override)
	TFunction<bool()> InGame;           // the reef is up (health map / main menu make sense)
	TFunction<FText()> StatusLine;      // start page: reef + detection server state
	TFunction<TOptional<float>()> LoadingProgress;
	TFunction<FText()> LoadingDetail;
};

class SRWMenu : public SCompoundWidget
{
public:
	SLATE_BEGIN_ARGS(SRWMenu) {}
	SLATE_END_ARGS()

	void Construct(const FArguments& InArgs, const FRWMenuCallbacks& InCallbacks);

	void SetPage(ERWMenuPage InPage) { Page = InPage; }
	ERWMenuPage GetPage() const { return Page; }

	virtual bool SupportsKeyboardFocus() const override { return true; }
	virtual FReply OnKeyDown(const FGeometry& MyGeometry, const FKeyEvent& InKeyEvent) override;

private:
	TSharedRef<SWidget> BuildStart();
	TSharedRef<SWidget> BuildLoading();
	TSharedRef<SWidget> BuildPause();
	TSharedRef<SWidget> BuildSettings();
	TSharedRef<SWidget> BuildScreenSection(const FText& Title, FRWScreenSettings* S);
	TSharedRef<SWidget> BuildWaterSection();
	TSharedRef<SWidget> BuildDetectSection();
	TSharedRef<SWidget> MakeButton(const FText& Label, const FText& Sub, TFunction<void()> OnClick,
		float Width, TFunction<bool()> Enabled = nullptr);

	FRWMenuCallbacks CB;
	ERWMenuPage Page = ERWMenuPage::Start;
};

class SRWLoadingSplash : public SCompoundWidget
{
public:
	SLATE_BEGIN_ARGS(SRWLoadingSplash) {}
	SLATE_END_ARGS()

	void Construct(const FArguments& InArgs);
};
