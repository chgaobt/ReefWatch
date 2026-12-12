// ReefWatchSim.
//
// AAUVPlayerController - the game flow around the AUV: start screen, loading screen, playing,
// pause menu and settings (Slate pages of SRWMenu, ReefWatchMenu.h).
//
//   tools\play.bat:  menu map (/Engine/Maps/Entry + AReefWatchMenuGameMode) shows the start
//                    screen; Start / Auto Survey opens the reef map with ?rwstart=free|survey
//                    behind the MoviePlayer loading screen, and the reef map keeps a loading
//                    page up until every splat tile reports loaded.
//   reef map, no flags (tools\run_sim.bat): the same start screen over the reef (nothing is
//                    sent to the detection server until Start).
//   -autosurvey / -sendonly / -nomenu / -boardnav / -mavnav: no start screen, straight into the old HUD.
// Esc opens the pause menu in every mode. The reef map is never left for another map: switching
// levels while the splats are resident crashes LCC4Unreal, so "Main menu" shows the start
// screen in place.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/PlayerController.h"
#include "ReefWatchSettings.h"
#include "AUVPlayerController.generated.h"

class SRWMenu;
class SWidget;
class AAUVPawn;
class AAUVHUD;
class ULiveSegComponent;

UENUM(BlueprintType)
enum class ERWFlowState : uint8
{
	StartScreen,
	Loading,        // waiting for the reef (in this map, or the level load from the menu map)
	Playing,
	Paused
};

UCLASS()
class REEFWATCHSIM_API AAUVPlayerController : public APlayerController
{
	GENERATED_BODY()

public:
	AAUVPlayerController();

	/** The reef map, opened from the menu map. */
	static const TCHAR* ReefMapPath;

	/** -autosurvey, -sendonly, -nomenu, -boardnav or -mavnav on the command line: scripted runs skip the start screen. */
	static bool CommandLineSkipsMenus();

	ERWFlowState GetFlowState() const { return State; }
	bool IsSettingsOpen() const;
	/** The HUD draws the driving HUD only while this is true. */
	bool ShowDrivingHud() const { return State == ERWFlowState::Playing || State == ERWFlowState::Paused; }
	/** Came through the start screen (the HUD then defaults to the two-screen layout). */
	bool UsedMenus() const { return bUsedMenus; }

	/** Console: RWMenu start | survey | settings | back | pause | resume | main | map | quit | water=<key> | detect=<key> | maskclasses=4|7 (as the Settings buttons: applied + saved). */
	UFUNCTION(Exec)
	void RWMenu(const FString& Command);

	/** Console: RWDetect synced | realtime | realtime_mc - switch the detection display live (not saved; the menu saves). */
	UFUNCTION(Exec)
	void RWDetect(const FString& Key);

	/** Console: RWMaskClasses 4 | 7 - mask in the 4 health classes or the model's 7 classes, from the next request (not saved; the menu saves). */
	UFUNCTION(Exec)
	void RWMaskClasses(const FString& Key);

	/** Console: RWWater training | tabuhan | clear | off - apply a water look live (not saved; the menu saves). */
	UFUNCTION(Exec)
	void RWWater(const FString& Key);

	/** Console: RWWaterParam <MPC parameter> <v> [g b] - set one MPC_Water value live (tuning; not saved). */
	UFUNCTION(Exec)
	void RWWaterParam(const FString& Name, float A, float B = -1.0f, float C = -1.0f);

	/** Longest the loading page waits for the splat tiles before it lets you in anyway, s. */
	UPROPERTY(EditAnywhere, Category = "ReefWatch")
	float MaxLoadingWaitSeconds = 120.0f;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual void SetupInputComponent() override;
	virtual void PlayerTick(float DeltaTime) override;
	virtual void OnPossess(APawn* InPawn) override;

private:
	void EnterStartScreen(bool bResetPawn);
	void BeginStart(bool bAutoSurvey);
	void EnterPlaying(bool bArmSurvey);
	void EnterPaused();
	void ResumePlaying();
	void OpenSettings();
	void CloseSettings();
	void ReturnToMainMenu();
	void QuitGame();
	void ToggleHealthMapView();
	void SetWaterFromMenu(const FString& Key);
	FString ActiveWaterKey() const;
	/** Apply a detection display (bSave: also keep it in the settings file, as the menu does). */
	void ApplyDetectMode(ERWDetectMode Mode, bool bSave, const TCHAR* Why);
	ERWDetectMode ActiveDetectMode() const;
	/** Apply "Mask classes" 4 | 7 (bSave: also keep it in the settings file, as the menu does). */
	void ApplyMaskClasses(int32 N, bool bSave, const TCHAR* Why);
	int32 ActiveMaskClasses() const;
	/** -rwshot=<file prefix> [-rwshotat=T1,T2,..] [-rwshotquit]: timed screenshots once the reef is up;
	 *  -rwdetectat=T:mode,..: switch the detection display at those times (flags-only testing). */
	void TickScreenshots();
	void OnEscape();
	void OnMenuKey();

	void ShowMenu(int32 Page);
	void HideMenu();
	void ApplyCapture();
	bool IsMenuMap() const;
	void CountTiles(int32& OutLoaded, int32& OutTotal) const;
	AAUVPawn* GetAUV() const;
	AAUVHUD* GetAUVHud() const;
	ULiveSegComponent* GetSeg() const;
	FText StatusLine() const;
	FText LoadingDetail() const;
	TOptional<float> LoadingProgress() const;

	ERWFlowState State = ERWFlowState::Playing;
	int32 SettingsReturnPage = 0;
	bool bSettingsOpen = false;
	bool bUsedMenus = false;
	bool bAutoSurveyRequested = false;
	bool bLevelLoadPending = false;    // menu map: open the reef map once the loading page has drawn
	int32 LevelLoadFrames = 0;
	float LoadingElapsed = 0.0f;
	int32 TilesLoaded = 0;
	int32 TilesTotal = 0;
	bool bStateApplied = false;
	FTransform StartTransform;
	bool bHaveStartTransform = false;

	TSharedPtr<SRWMenu> Menu;
	TSharedPtr<SWidget> MenuContainer;

	// -rwshot (developer screenshots, flags only)
	bool bShotParsed = false;
	FString ShotPrefix;
	TArray<float> ShotTimes;
	int32 ShotIndex = 0;
	double ShotReadyTime = -1.0;
	double ShotStartTime = -1.0;
	double ShotQuitAt = -1.0;
	bool bShotQuit = false;
	// -rwdetectat=T:mode,T:mode (switch the detection display live at T s after ready; testing)
	TArray<TPair<float, ERWDetectMode>> DetectSchedule;
	int32 DetectScheduleIndex = 0;
};
