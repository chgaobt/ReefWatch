// ReefWatchSim.

#include "AUVPlayerController.h"
#include "AUVHUD.h"
#include "AUVPawn.h"
#include "LiveSegComponent.h"
#include "ReefWatchMenu.h"
#include "ReefWatchMenuGameMode.h"
#include "ReefWatchSettings.h"
#include "ReefWatchWater.h"
#include "ReefWatchSim.h"

#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Framework/Application/SlateApplication.h"
#include "Kismet/GameplayStatics.h"
#include "Kismet/KismetSystemLibrary.h"
#include "LCCActorBase.h"
#include "LCCComponentBase.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "MoviePlayer.h"
#include "Misc/Paths.h"
#include "UnrealClient.h"
#include "Widgets/SWeakWidget.h"

#define LOCTEXT_NAMESPACE "ReefWatchFlow"

const TCHAR* AAUVPlayerController::ReefMapPath = TEXT("/Game/Maps/LVL_ReefWatch_AUV");

AAUVPlayerController::AAUVPlayerController()
{
	PrimaryActorTick.bTickEvenWhenPaused = true;    // the menus run while the world is paused
}

bool AAUVPlayerController::CommandLineSkipsMenus()
{
	const TCHAR* Cmd = FCommandLine::Get();
	return FParse::Param(Cmd, TEXT("autosurvey")) || FParse::Param(Cmd, TEXT("sendonly"))
		|| FParse::Param(Cmd, TEXT("nomenu")) || FParse::Param(Cmd, TEXT("boardnav"))
		|| FParse::Param(Cmd, TEXT("mavnav"));      // the board flies it: a menu click would disarm the board
}

bool AAUVPlayerController::IsMenuMap() const
{
	const UWorld* W = GetWorld();
	return W && W->GetAuthGameMode() && W->GetAuthGameMode()->IsA<AReefWatchMenuGameMode>();
}

bool AAUVPlayerController::IsSettingsOpen() const
{
	return bSettingsOpen;
}

AAUVPawn* AAUVPlayerController::GetAUV() const
{
	return Cast<AAUVPawn>(GetPawn());
}

AAUVHUD* AAUVPlayerController::GetAUVHud() const
{
	return Cast<AAUVHUD>(GetHUD());
}

ULiveSegComponent* AAUVPlayerController::GetSeg() const
{
	AAUVPawn* P = GetAUV();
	return P ? P->GetLiveSeg() : nullptr;
}

void AAUVPlayerController::CountTiles(int32& OutLoaded, int32& OutTotal) const
{
	OutLoaded = OutTotal = 0;
	for (TActorIterator<ALCCActorBase> It(GetWorld()); It; ++It)
	{
		++OutTotal;
		if (ULCCComponentBase* Comp = It->GetLCCComponent())
		{
			OutLoaded += Comp->CheckIfLoaded() ? 1 : 0;
		}
	}
}

// ------------------------------------------------------------------------------ lifecycle
void AAUVPlayerController::BeginPlay()
{
	Super::BeginPlay();
	if (!IsLocalController())
	{
		return;
	}
	FReefWatchSettings::Get();                      // load the saved HUD settings once

	const UWorld* W = GetWorld();
	if (IsMenuMap())
	{
		bUsedMenus = true;
		EnterStartScreen(false);
	}
	else if (W && W->URL.HasOption(TEXT("rwstart")))
	{
		// arrived from the menu map's Start / Auto Survey: finish loading, then go
		bUsedMenus = true;
		bAutoSurveyRequested = FString(W->URL.GetOption(TEXT("rwstart="), TEXT("free"))).Equals(TEXT("survey"), ESearchCase::IgnoreCase);
		State = ERWFlowState::Loading;
		LoadingElapsed = 0.0f;
		ShowMenu(static_cast<int32>(ERWMenuPage::Loading));
		UE_LOG(LogCoralAUV, Log, TEXT("Flow: reef map opened from the start screen (%s) - loading page until the tiles report loaded"),
			bAutoSurveyRequested ? TEXT("auto survey") : TEXT("free drive"));
	}
	else if (CommandLineSkipsMenus())
	{
		State = ERWFlowState::Playing;              // scripted run: exactly the old behaviour
		UE_LOG(LogCoralAUV, Log, TEXT("Flow: -autosurvey / -boardnav / -mavnav / -sendonly / -nomenu - no start screen"));
	}
	else
	{
		bUsedMenus = true;
		EnterStartScreen(false);
	}
	bStateApplied = false;                          // re-applied once the pawn exists
}

void AAUVPlayerController::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (MenuContainer.IsValid() && GEngine && GEngine->GameViewport)
	{
		GEngine->GameViewport->RemoveViewportWidgetContent(MenuContainer.ToSharedRef());
	}
	MenuContainer.Reset();
	Menu.Reset();
	if (bUsedMenus)
	{
		FReefWatchSettings::Get().Save();
	}
	Super::EndPlay(EndPlayReason);
}

void AAUVPlayerController::SetupInputComponent()
{
	Super::SetupInputComponent();
	if (InputComponent)
	{
		InputComponent->BindAction(TEXT("AUV_Menu"), IE_Pressed, this, &AAUVPlayerController::OnMenuKey).bExecuteWhenPaused = true;
	}
}

void AAUVPlayerController::OnPossess(APawn* InPawn)
{
	Super::OnPossess(InPawn);
	bStateApplied = false;
}

void AAUVPlayerController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);

	if (!bStateApplied && (GetPawn() != nullptr || IsMenuMap()))
	{
		// The pawn's BeginPlay may run after ours; apply the capture gate and the input mode
		// once both exist. The start pose is remembered for "Main menu".
		bStateApplied = true;
		if (AAUVPawn* P = GetAUV())
		{
			StartTransform = P->GetActorTransform();
			bHaveStartTransform = true;
		}
		ApplyCapture();
		if (MenuContainer.IsValid() && State != ERWFlowState::Playing)
		{
			ShowMenu(static_cast<int32>(Menu->GetPage()));
		}
	}

	CountTiles(TilesLoaded, TilesTotal);
	TickScreenshots();

	if (State == ERWFlowState::Loading)
	{
		if (bLevelLoadPending)
		{
			// let the loading page reach the screen first, then open the reef behind the
			// MoviePlayer loading screen (LoadMap blocks the game thread while it reads the tiles)
			if (++LevelLoadFrames >= 3)
			{
				bLevelLoadPending = false;
				if (IsMoviePlayerEnabled() && GetMoviePlayer())
				{
					FLoadingScreenAttributes A;
					A.bAutoCompleteWhenLoadingCompletes = true;
					A.bMoviesAreSkippable = false;
					A.bWaitForManualStop = false;
					A.MinimumLoadingScreenDisplayTime = 0.5f;
					A.WidgetLoadingScreen = SNew(SRWLoadingSplash);
					GetMoviePlayer()->SetupLoadingScreen(A);
				}
				const TCHAR* Opt = bAutoSurveyRequested ? TEXT("rwstart=survey") : TEXT("rwstart=free");
				UE_LOG(LogCoralAUV, Log, TEXT("Flow: opening %s?%s (MoviePlayer loading screen %s)"), ReefMapPath, Opt,
					IsMoviePlayerEnabled() ? TEXT("on") : TEXT("off"));
				UGameplayStatics::OpenLevel(this, FName(ReefMapPath), true, Opt);
			}
			return;
		}
		LoadingElapsed += FMath::Min(DeltaTime, 0.25f);
		const bool bTiles = (TilesTotal == 0 || TilesLoaded == TilesTotal);
		if ((bTiles && LoadingElapsed >= 0.75f) || LoadingElapsed > MaxLoadingWaitSeconds)
		{
			UE_LOG(LogCoralAUV, Log, TEXT("Flow: reef ready (%d/%d tiles) after %.1f s%s"), TilesLoaded, TilesTotal, LoadingElapsed,
				bTiles ? TEXT("") : TEXT(" - timed out, entering anyway"));
			EnterPlaying(bAutoSurveyRequested);
		}
	}
}

// ------------------------------------------------------------------------------ menu plumbing
void AAUVPlayerController::ShowMenu(int32 Page)
{
	if (!Menu.IsValid())
	{
		TWeakObjectPtr<AAUVPlayerController> Self(this);
		FRWMenuCallbacks CB;
		CB.Start = [Self](bool bAuto) { if (Self.IsValid()) { Self->BeginStart(bAuto); } };
		CB.OpenSettings = [Self]() { if (Self.IsValid()) { Self->OpenSettings(); } };
		CB.Back = [Self]() { if (Self.IsValid()) { Self->CloseSettings(); } };
		CB.Resume = [Self]() { if (Self.IsValid()) { Self->ResumePlaying(); } };
		CB.MainMenu = [Self]() { if (Self.IsValid()) { Self->ReturnToMainMenu(); } };
		CB.Quit = [Self]() { if (Self.IsValid()) { Self->QuitGame(); } };
		CB.HealthMap = [Self]() { if (Self.IsValid()) { Self->ToggleHealthMapView(); } };
		CB.Escape = [Self]() { if (Self.IsValid()) { Self->OnEscape(); } };
		CB.SettingsChanged = []() {};
		CB.ResetSettings = [Self]()
		{
			FReefWatchSettings::Get().ResetDefaults();
			if (Self.IsValid())
			{
				Self->SetWaterFromMenu(FReefWatchSettings::Get().Water);
				Self->ApplyDetectMode(FReefWatchSettings::Get().DetectMode, true, TEXT("settings reset"));
				Self->ApplyMaskClasses(FReefWatchSettings::Get().MaskClasses, true, TEXT("settings reset"));
			}
		};
		CB.DetectModeChanged = [Self](ERWDetectMode M) { if (Self.IsValid()) { Self->ApplyDetectMode(M, true, TEXT("settings menu")); } };
		CB.ActiveDetectMode = [Self]() { return Self.IsValid() ? Self->ActiveDetectMode() : FReefWatchSettings::Get().DetectMode; };
		CB.MaskClassesChanged = [Self](int32 N) { if (Self.IsValid()) { Self->ApplyMaskClasses(N, true, TEXT("settings menu")); } };
		CB.ActiveMaskClasses = [Self]() { return Self.IsValid() ? Self->ActiveMaskClasses() : FReefWatchSettings::Get().MaskClasses; };
		CB.WaterChanged = [Self](const FString& Key) { if (Self.IsValid()) { Self->SetWaterFromMenu(Key); } };
		CB.ActiveWater = [Self]() { return Self.IsValid() ? Self->ActiveWaterKey() : FString(); };
		CB.InGame = [Self]() { return Self.IsValid() && !Self->IsMenuMap() && Self->ShowDrivingHud(); };
		CB.StatusLine = [Self]() { return Self.IsValid() ? Self->StatusLine() : FText::GetEmpty(); };
		CB.LoadingProgress = [Self]() { return Self.IsValid() ? Self->LoadingProgress() : TOptional<float>(); };
		CB.LoadingDetail = [Self]() { return Self.IsValid() ? Self->LoadingDetail() : FText::GetEmpty(); };
		Menu = SNew(SRWMenu, CB);
	}
	Menu->SetPage(static_cast<ERWMenuPage>(Page));

	if (!MenuContainer.IsValid() && GEngine && GEngine->GameViewport)
	{
		MenuContainer = SNew(SWeakWidget).PossiblyNullContent(Menu.ToSharedRef());
		GEngine->GameViewport->AddViewportWidgetContent(MenuContainer.ToSharedRef(), 50);
	}

	FInputModeUIOnly Mode;
	Mode.SetWidgetToFocus(Menu);
	Mode.SetLockMouseToViewportBehavior(EMouseLockMode::DoNotLock);
	SetInputMode(Mode);
	bShowMouseCursor = true;
}

void AAUVPlayerController::HideMenu()
{
	if (MenuContainer.IsValid() && GEngine && GEngine->GameViewport)
	{
		GEngine->GameViewport->RemoveViewportWidgetContent(MenuContainer.ToSharedRef());
	}
	MenuContainer.Reset();
	SetInputMode(FInputModeGameOnly());
	bShowMouseCursor = false;
	if (FSlateApplication::IsInitialized())
	{
		FSlateApplication::Get().SetAllUserFocusToGameViewport();
	}
}

void AAUVPlayerController::ApplyCapture()
{
	// Nothing is captured (or sent to the detection server, or recorded) until Start.
	if (ULiveSegComponent* Seg = GetSeg())
	{
		Seg->bCaptureEnabled = (State == ERWFlowState::Playing || State == ERWFlowState::Paused);
	}
}

// ------------------------------------------------------------------------------ states
void AAUVPlayerController::EnterStartScreen(bool bResetPawn)
{
	State = ERWFlowState::StartScreen;
	bSettingsOpen = false;
	SetPause(false);
	if (AAUVPawn* P = GetAUV())
	{
		P->CancelAutoSurvey();
		P->StopAutopilot();
		if (bResetPawn && bHaveStartTransform)
		{
			P->SetActorTransform(StartTransform, false, nullptr, ETeleportType::TeleportPhysics);
			P->CurrentVelocity = FVector::ZeroVector;
		}
	}
	if (AAUVHUD* Hud = GetAUVHud())
	{
		Hud->SetHealthMapView(false);
	}
	ApplyCapture();
	ShowMenu(static_cast<int32>(ERWMenuPage::Start));
	UE_LOG(LogCoralAUV, Log, TEXT("Flow: start screen%s"), IsMenuMap() ? TEXT(" (menu map: the reef loads on Start)") : TEXT(""));
}

void AAUVPlayerController::BeginStart(bool bAutoSurvey)
{
	bAutoSurveyRequested = bAutoSurvey;
	bUsedMenus = true;
	FReefWatchSettings::Get().Save();
	State = ERWFlowState::Loading;
	LoadingElapsed = 0.0f;
	if (IsMenuMap())
	{
		bLevelLoadPending = true;
		LevelLoadFrames = 0;
		ShowMenu(static_cast<int32>(ERWMenuPage::Loading));
		return;
	}
	CountTiles(TilesLoaded, TilesTotal);
	if (TilesTotal == 0 || TilesLoaded == TilesTotal)
	{
		EnterPlaying(bAutoSurvey);                  // the reef is already up: no loading page
		return;
	}
	ShowMenu(static_cast<int32>(ERWMenuPage::Loading));
}

void AAUVPlayerController::EnterPlaying(bool bArmSurvey)
{
	State = ERWFlowState::Playing;
	bSettingsOpen = false;
	SetPause(false);
	HideMenu();
	ApplyCapture();
	AAUVHUD* Hud = GetAUVHud();
	if (Hud && bUsedMenus)
	{
		Hud->SetMode(EAUVHudMode::Screens);
	}
	if (AAUVPawn* P = GetAUV())
	{
		if (bArmSurvey)
		{
			P->ArmAutoSurvey(1.0f);
		}
	}
	if (Hud)
	{
		Hud->NotifyToast(bArmSurvey ? TEXT("AUTO SURVEY: starts once the detection server answers  (P takes over)")
			: TEXT("FREE DRIVE: W/A/S/D + mouse  -  Esc for the menu"));
	}
	UE_LOG(LogCoralAUV, Log, TEXT("Flow: playing (%s)"), bArmSurvey ? TEXT("auto survey") : TEXT("free drive"));
}

void AAUVPlayerController::EnterPaused()
{
	if (State != ERWFlowState::Playing)
	{
		return;
	}
	State = ERWFlowState::Paused;
	SetPause(true);
	ShowMenu(static_cast<int32>(ERWMenuPage::Pause));
}

void AAUVPlayerController::ResumePlaying()
{
	State = ERWFlowState::Playing;
	bSettingsOpen = false;
	SetPause(false);
	HideMenu();
	ApplyCapture();
}

void AAUVPlayerController::OpenSettings()
{
	if (Menu.IsValid() && !bSettingsOpen)
	{
		SettingsReturnPage = static_cast<int32>(Menu->GetPage());
	}
	bSettingsOpen = true;
	ShowMenu(static_cast<int32>(ERWMenuPage::Settings));
}

void AAUVPlayerController::CloseSettings()
{
	FReefWatchSettings::Get().Save();
	bSettingsOpen = false;
	ShowMenu(SettingsReturnPage);
}

void AAUVPlayerController::ReturnToMainMenu()
{
	EnterStartScreen(true);
}

void AAUVPlayerController::QuitGame()
{
	FReefWatchSettings::Get().Save();
	UE_LOG(LogCoralAUV, Log, TEXT("Flow: quit from the menu"));
	UKismetSystemLibrary::QuitGame(this, this, EQuitPreference::Quit, false);
}

void AAUVPlayerController::ToggleHealthMapView()
{
	if (IsMenuMap() || !(State == ERWFlowState::Playing || State == ERWFlowState::Paused))
	{
		return;
	}
	if (bSettingsOpen)
	{
		FReefWatchSettings::Get().Save();
	}
	if (State == ERWFlowState::Paused || bSettingsOpen)
	{
		ResumePlaying();
	}
	if (AAUVHUD* Hud = GetAUVHud())
	{
		Hud->SetHealthMapView(true);
	}
}

void AAUVPlayerController::SetWaterFromMenu(const FString& Key)
{
	const FString K = FReefWatchWater::Canonical(Key);
	if (K.IsEmpty())
	{
		return;
	}
	FReefWatchSettings& Set = FReefWatchSettings::Get();
	Set.Water = K;
	Set.Save();
	if (IsMenuMap())
	{
		UE_LOG(LogCoralAUV, Log, TEXT("WATER: '%s' chosen in the start menu - applied when the reef loads"), *K);
		return;
	}
	FReefWatchWater::Apply(GetWorld(), K, TEXT("settings menu"));
}

FString AAUVPlayerController::ActiveWaterKey() const
{
	if (!IsMenuMap() && !FReefWatchWater::ActiveKey().IsEmpty())
	{
		return FReefWatchWater::ActiveKey();
	}
	return FReefWatchWater::StartupKey();
}

void AAUVPlayerController::ApplyDetectMode(ERWDetectMode Mode, bool bSave, const TCHAR* Why)
{
	if (bSave)
	{
		FReefWatchSettings& Set = FReefWatchSettings::Get();
		Set.DetectMode = Mode;
		Set.Save();
	}
	ULiveSegComponent* Seg = GetSeg();
	const bool bChanged = Seg && Seg->GetDetectMode() != Mode;
	if (Seg)
	{
		Seg->SetDetectMode(Mode);              // reconnects when the link changes (synced <-> streaming)
	}
	UE_LOG(LogCoralAUV, Log, TEXT("DETECT: display '%s' (%s)%s"), FReefWatchSettings::DetectModeKey(Mode), Why,
		Seg ? TEXT("") : TEXT(" - applied when the reef loads"));
	if (bChanged)
	{
		if (AAUVHUD* Hud = GetAUVHud())
		{
			Hud->NotifyToast(FString::Printf(TEXT("DETECTION DISPLAY: %s"), FReefWatchSettings::DetectModeLabel(Mode)).ToUpper());
		}
	}
}

ERWDetectMode AAUVPlayerController::ActiveDetectMode() const
{
	const ULiveSegComponent* Seg = GetSeg();
	return Seg ? Seg->GetDetectMode() : FReefWatchSettings::Get().DetectMode;
}

void AAUVPlayerController::ApplyMaskClasses(int32 N, bool bSave, const TCHAR* Why)
{
	N = (N == 7) ? 7 : 4;
	if (bSave)
	{
		FReefWatchSettings& Set = FReefWatchSettings::Get();
		Set.MaskClasses = N;
		Set.Save();
	}
	ULiveSegComponent* Seg = GetSeg();
	const bool bChanged = Seg && Seg->GetRequestedMaskClasses() != N;
	if (Seg)
	{
		Seg->SetMaskClasses(N);                // the next request carries (or drops) WANT_NATIVE_CLASSES
	}
	UE_LOG(LogCoralAUV, Log, TEXT("MASKCLASSES: %d (%s)%s"), N, Why, Seg ? TEXT("") : TEXT(" - applied when the reef loads"));
	if (bChanged)
	{
		if (AAUVHUD* Hud = GetAUVHud())
		{
			Hud->NotifyToast(FString::Printf(TEXT("MASK CLASSES: %s"), FReefWatchSettings::MaskClassesLabel(N)).ToUpper());
		}
	}
}

int32 AAUVPlayerController::ActiveMaskClasses() const
{
	const ULiveSegComponent* Seg = GetSeg();
	return Seg ? Seg->GetRequestedMaskClasses() : FReefWatchSettings::Get().MaskClasses;
}

void AAUVPlayerController::RWMaskClasses(const FString& Key)
{
	int32 N = 4;
	if (!FReefWatchSettings::ParseMaskClasses(Key, N))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("RWMaskClasses: '%s' is not 4 | 7"), *Key);
		return;
	}
	ApplyMaskClasses(N, false, TEXT("console RWMaskClasses"));
}

void AAUVPlayerController::RWDetect(const FString& Key)
{
	ERWDetectMode M;
	if (!FReefWatchSettings::ParseDetectMode(Key, M))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("RWDetect: '%s' is not synced | realtime | realtime_mc"), *Key);
		return;
	}
	ApplyDetectMode(M, false, TEXT("console RWDetect"));
}

void AAUVPlayerController::TickScreenshots()
{
	if (!bShotParsed)
	{
		bShotParsed = true;
		const TCHAR* Cmd = FCommandLine::Get();
		FString Sched;
		if (FParse::Value(Cmd, TEXT("rwdetectat="), Sched, /*bShouldStopOnSeparator=*/false))
		{
			TArray<FString> Items;
			Sched.ParseIntoArray(Items, TEXT(","));
			for (const FString& It : Items)
			{
				FString T, K;
				ERWDetectMode M;
				if (It.Split(TEXT(":"), &T, &K) && FReefWatchSettings::ParseDetectMode(K, M))
				{
					DetectSchedule.Add(TPair<float, ERWDetectMode>(FCString::Atof(*T), M));
				}
			}
			DetectSchedule.Sort([](const TPair<float, ERWDetectMode>& A, const TPair<float, ERWDetectMode>& B) { return A.Key < B.Key; });
			UE_LOG(LogCoralAUV, Log, TEXT("RWSHOT: %d scheduled detection-display switches (%s)"), DetectSchedule.Num(), *Sched);
		}
		ShotStartTime = FPlatformTime::Seconds();
		if (!FParse::Value(Cmd, TEXT("rwshot="), ShotPrefix) || ShotPrefix.IsEmpty())
		{
			ShotPrefix.Reset();
			if (DetectSchedule.Num() == 0)
			{
				return;
			}
		}
		FString At = TEXT("30");
		FParse::Value(Cmd, TEXT("rwshotat="), At, /*bShouldStopOnSeparator=*/false);
		TArray<FString> Parts;
		At.ParseIntoArray(Parts, TEXT(","));
		for (const FString& P : Parts)
		{
			if (!ShotPrefix.IsEmpty())
			{
				ShotTimes.Add(FMath::Max(0.0f, FCString::Atof(*P)));
			}
		}
		ShotTimes.Sort();
		bShotQuit = FParse::Param(Cmd, TEXT("rwshotquit"));
		UE_LOG(LogCoralAUV, Log, TEXT("RWSHOT: %d screenshot(s) to %s* at %s s after the reef is up and detection is online%s"),
			ShotTimes.Num(), *ShotPrefix, *At, bShotQuit ? TEXT(", then quit") : TEXT(""));
	}
	if (ShotPrefix.IsEmpty() && DetectSchedule.Num() == 0)
	{
		return;
	}
	const double Now = FPlatformTime::Seconds();
	if (ShotReadyTime >= 0.0 && DetectScheduleIndex < DetectSchedule.Num()
		&& Now - ShotReadyTime >= DetectSchedule[DetectScheduleIndex].Key)
	{
		ApplyDetectMode(DetectSchedule[DetectScheduleIndex].Value, false, TEXT("-rwdetectat"));
		++DetectScheduleIndex;
	}
	if (ShotQuitAt > 0.0)
	{
		if (Now >= ShotQuitAt)
		{
			ShotQuitAt = -1.0;
			UE_LOG(LogCoralAUV, Log, TEXT("RWSHOT: done - quitting (-rwshotquit)"));
			UKismetSystemLibrary::QuitGame(this, this, EQuitPreference::Quit, false);
		}
		return;
	}
	if (ShotIndex >= ShotTimes.Num() && (ShotReadyTime >= 0.0 || DetectSchedule.Num() == 0))
	{
		return;
	}
	if (ShotReadyTime < 0.0)
	{
		const ULiveSegComponent* Seg = GetSeg();
		const bool bTiles = TilesTotal > 0 && TilesLoaded == TilesTotal;
		const bool bSeg = Seg && (Seg->bOnline || Seg->bSendOnly);
		if ((bTiles && bSeg && ShowDrivingHud()) || Now - ShotStartTime > 180.0)
		{
			ShotReadyTime = Now;
			UE_LOG(LogCoralAUV, Log, TEXT("RWSHOT: ready (tiles %d/%d, detection %s)"), TilesLoaded, TilesTotal,
				bSeg ? TEXT("online") : TEXT("offline"));
		}
		return;
	}
	if (Now - ShotReadyTime >= ShotTimes[ShotIndex])
	{
		const ULiveSegComponent* Seg = GetSeg();
		const FString Mode = Seg ? FReefWatchSettings::DetectModeKey(Seg->GetDetectMode()) : TEXT("nomode");
		const FString Path = FPaths::ConvertRelativePathToFull(FString::Printf(TEXT("%s_%s_t%03d.png"), *ShotPrefix, *Mode,
			FMath::RoundToInt(ShotTimes[ShotIndex])));
		FScreenshotRequest::RequestScreenshot(Path, /*bInShowUI=*/true, /*bAddFilenameSuffix=*/false);
		UE_LOG(LogCoralAUV, Log, TEXT("RWSHOT: %s (mask age %.0f ms, %s)"), *Path, Seg ? Seg->MaskAgeMs : 0.0f,
			Seg ? *Seg->SourceLabel() : TEXT("-"));
		++ShotIndex;
		if (ShotIndex >= ShotTimes.Num() && bShotQuit)
		{
			ShotQuitAt = Now + 3.0;
		}
	}
}

void AAUVPlayerController::RWWater(const FString& Key)
{
	const FString K = FReefWatchWater::Canonical(Key);
	if (K.IsEmpty())
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("RWWater: '%s' is not a preset (training | tabuhan | clear | off); active '%s', presets from %s"),
			*Key, *FReefWatchWater::ActiveKey(), *FReefWatchWater::Source());
		return;
	}
	FReefWatchWater::Apply(GetWorld(), K, TEXT("console RWWater"));
}

void AAUVPlayerController::RWWaterParam(const FString& Name, float A, float B, float C)
{
	TArray<float> V = { A };
	if (B >= 0.0f && C >= 0.0f)
	{
		V = { A, B, C };
	}
	if (!FReefWatchWater::SetParam(GetWorld(), FName(*Name), V))
	{
		UE_LOG(LogCoralAUV, Warning, TEXT("RWWaterParam: could not set %s"), *Name);
	}
}

void AAUVPlayerController::OnEscape()
{
	if (bSettingsOpen)
	{
		CloseSettings();
	}
	else if (State == ERWFlowState::Paused)
	{
		ResumePlaying();
	}
}

void AAUVPlayerController::OnMenuKey()
{
	AAUVHUD* Hud = GetAUVHud();
	if (Hud && Hud->IsHealthMapView())
	{
		Hud->SetHealthMapView(false);               // Esc first closes the full health map
		return;
	}
	if (State == ERWFlowState::Playing)
	{
		EnterPaused();
	}
}

void AAUVPlayerController::RWMenu(const FString& Command)
{
	const FString C = Command.TrimStartAndEnd().ToLower();
	if (C.StartsWith(TEXT("water=")) || C.StartsWith(TEXT("water ")))
	{
		SetWaterFromMenu(C.Mid(6).TrimStartAndEnd());   // same path as the Settings page buttons (saved)
		return;
	}
	if (C.StartsWith(TEXT("detect=")) || C.StartsWith(TEXT("detect ")))
	{
		ERWDetectMode M;
		if (FReefWatchSettings::ParseDetectMode(C.Mid(7), M))
		{
			ApplyDetectMode(M, true, TEXT("console RWMenu detect="));   // as the Settings buttons (saved)
		}
		else
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("RWMenu: detect=%s is not synced | realtime | realtime_mc"), *C.Mid(7));
		}
		return;
	}
	if (C.StartsWith(TEXT("maskclasses=")))
	{
		int32 N = 4;
		if (FReefWatchSettings::ParseMaskClasses(C.Mid(12), N))
		{
			ApplyMaskClasses(N, true, TEXT("console RWMenu maskclasses="));   // as the Settings buttons (saved)
		}
		else
		{
			UE_LOG(LogCoralAUV, Warning, TEXT("RWMenu: maskclasses=%s is not 4 | 7"), *C.Mid(12));
		}
		return;
	}
	if (C == TEXT("start")) { BeginStart(false); }
	else if (C == TEXT("survey")) { BeginStart(true); }
	else if (C == TEXT("settings")) { OpenSettings(); }
	else if (C == TEXT("back")) { CloseSettings(); }
	else if (C == TEXT("pause")) { EnterPaused(); }
	else if (C == TEXT("resume")) { ResumePlaying(); }
	else if (C == TEXT("main")) { ReturnToMainMenu(); }
	else if (C == TEXT("map")) { ToggleHealthMapView(); }
	else if (C == TEXT("quit")) { QuitGame(); }
	else { UE_LOG(LogCoralAUV, Warning, TEXT("RWMenu: unknown command '%s'"), *Command); }
}

// ------------------------------------------------------------------------------ texts
FText AAUVPlayerController::StatusLine() const
{
	if (IsMenuMap())
	{
		return LOCTEXT("StatusMenuMap", "The reef loads when you press Start.");
	}
	const ULiveSegComponent* Seg = GetSeg();
	const FString Server = (Seg == nullptr) ? FString(TEXT("no AUV"))
		: (Seg->IsServerConnected() ? FString::Printf(TEXT("connected (%s:%d)"), *Seg->ServerHost, Seg->ServerPort)
			: FString::Printf(TEXT("not connected (%s:%d) - start it with tools\\play.bat"), *Seg->ServerHost, Seg->ServerPort));
	return FText::FromString(FString::Printf(TEXT("Reef: %d / %d tiles loaded    Detection server: %s"), TilesLoaded, TilesTotal, *Server));
}

FText AAUVPlayerController::LoadingDetail() const
{
	if (IsMenuMap())
	{
		return LOCTEXT("OpeningReef", "opening the reef map ...");
	}
	const ULiveSegComponent* Seg = GetSeg();
	const bool bServer = Seg && Seg->IsServerConnected();
	return FText::FromString(FString::Printf(TEXT("%d / %d tiles loaded    detection server %s"), TilesLoaded, TilesTotal,
		bServer ? TEXT("connected") : TEXT("not connected yet")));
}

TOptional<float> AAUVPlayerController::LoadingProgress() const
{
	if (IsMenuMap() || TilesTotal == 0)
	{
		return TOptional<float>();                  // marquee
	}
	return static_cast<float>(TilesLoaded) / static_cast<float>(TilesTotal);
}

#undef LOCTEXT_NAMESPACE
