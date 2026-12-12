// ReefWatchSim. Primary game module implementation.
//
// Besides declaring the primary game module this file carries the EDITOR-ONLY
// "PIE VRAM guard" (origin: CoralUnreal artifacts_auv/reports/INTEGRATION.md §2):
//
//   PIE duplicates the world, so LCC4Unreal holds the 9-tile / 28.2 M-splat reef TWICE
//   (~2.75 GB each). On an 8 GB GPU that pushed D3D12 ~400 MB past its local budget and
//   killed the device (DXGI_ERROR_DEVICE_HUNG) twice. The editor world is not rendered
//   while PIE runs in-viewport, so its copy can simply be dropped for the duration.
//
// This used to be a manual three-step Python dance (cache / unload / reload around PIE in the
// original SweetCoralsUE_Test project). It is now automatic:
//
//   FEditorDelegates::PreBeginPIE   -> cache the editor world's ALCCActorBase list + load paths
//                                      (must happen BEFORE PIE duplicates the world, and BEFORE
//                                      UnLoad() clears DefaultLoadPath)
//   FEditorDelegates::PostPIEStarted-> arm a ticker; once the PIE world's splats report
//                                      CheckIfLoaded() (or after PIELoadTimeout), UnLoad() the
//                                      EDITOR world's copies -> frees ~2.4 GB
//   FEditorDelegates::EndPIE        -> Load() them back from the cached paths (async, 5-9 s)
//
// Disable at runtime with `r.CoralAUV.AutoPIEVram 0` if you ever need both copies resident.

#include "ReefWatchSim.h"
#include "Modules/ModuleManager.h"

#if WITH_EDITOR
#include "Editor.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Containers/Ticker.h"
#include "HAL/IConsoleManager.h"
#include "LCCActorBase.h"
#include "LCCComponentBase.h"
#endif

DEFINE_LOG_CATEGORY(LogCoralAUV);

#if WITH_EDITOR

static TAutoConsoleVariable<int32> CVarAutoPIEVram(
	TEXT("r.CoralAUV.AutoPIEVram"),
	1,
	TEXT("1 (default): automatically unload the EDITOR world's LCC splat actors while PIE runs and ")
	TEXT("reload them on stop, so the reef is not resident twice on an 8 GB GPU. 0: leave them alone."),
	ECVF_Default);

/** Seconds to wait after PIE start for the PIE world's splats to report loaded before unloading anyway. */
static constexpr float kPIELoadTimeout = 14.0f;
/** Never unload sooner than this after PIE start (lets the duplicated world settle). */
static constexpr float kPIEMinDelay = 1.0f;
/** Seconds to wait after EndPIE before reloading the editor world's splats. */
static constexpr float kReloadDelay = 0.75f;
/** Ticker period. */
static constexpr float kTickPeriod = 0.25f;

#endif // WITH_EDITOR

/**
 * Primary game module. Adds the editor-only PIE VRAM guard described above; in a packaged
 * build it is exactly FDefaultGameModuleImpl.
 */
class FReefWatchSimGameModule : public FDefaultGameModuleImpl
{
public:
	virtual void StartupModule() override;
	virtual void ShutdownModule() override;

#if WITH_EDITOR
private:
	struct FCachedSplat
	{
		TWeakObjectPtr<ALCCActorBase> Actor;
		FString Path;
	};

	void OnPreBeginPIE(const bool bIsSimulating);
	void OnPostPIEStarted(const bool bIsSimulating);
	void OnEndPIE(const bool bIsSimulating);

	/** Cache the editor world's splat actors and their load paths. Safe to call repeatedly. */
	void CacheEditorSplats();
	/** UnLoad() every cached editor-world splat. */
	void UnloadEditorSplats();
	/** Load() every cached editor-world splat back from its cached path. */
	void ReloadEditorSplats();

	bool TickUnload(float Dt);
	bool TickReload(float Dt);
	void ClearTicker(FTSTicker::FDelegateHandle& Handle);

	TArray<FCachedSplat> CachedSplats;
	FTSTicker::FDelegateHandle UnloadTicker;
	FTSTicker::FDelegateHandle ReloadTicker;
	float Elapsed = 0.0f;
	bool bUnloadedForPIE = false;

	FDelegateHandle PreBeginPIEHandle;
	FDelegateHandle PostPIEStartedHandle;
	FDelegateHandle EndPIEHandle;
#endif // WITH_EDITOR
};

void FReefWatchSimGameModule::StartupModule()
{
#if WITH_EDITOR
	PreBeginPIEHandle    = FEditorDelegates::PreBeginPIE.AddRaw(this, &FReefWatchSimGameModule::OnPreBeginPIE);
	PostPIEStartedHandle = FEditorDelegates::PostPIEStarted.AddRaw(this, &FReefWatchSimGameModule::OnPostPIEStarted);
	EndPIEHandle         = FEditorDelegates::EndPIE.AddRaw(this, &FReefWatchSimGameModule::OnEndPIE);
	UE_LOG(LogCoralAUV, Log, TEXT("PIE VRAM guard armed (PreBeginPIE / PostPIEStarted / EndPIE)."));
#endif
}

void FReefWatchSimGameModule::ShutdownModule()
{
#if WITH_EDITOR
	ClearTicker(UnloadTicker);
	ClearTicker(ReloadTicker);
	FEditorDelegates::PreBeginPIE.Remove(PreBeginPIEHandle);
	FEditorDelegates::PostPIEStarted.Remove(PostPIEStartedHandle);
	FEditorDelegates::EndPIE.Remove(EndPIEHandle);
	CachedSplats.Reset();
#endif
}

#if WITH_EDITOR

void FReefWatchSimGameModule::ClearTicker(FTSTicker::FDelegateHandle& Handle)
{
	if (Handle.IsValid())
	{
		FTSTicker::GetCoreTicker().RemoveTicker(Handle);
		Handle.Reset();
	}
}

void FReefWatchSimGameModule::CacheEditorSplats()
{
	if (!GEditor)
	{
		return;
	}
	UWorld* EditorWorld = GEditor->GetEditorWorldContext().World();
	if (!EditorWorld)
	{
		return;
	}

	// Keep a map of what we already know so a second cache pass cannot overwrite a good path
	// with the empty string an already-unloaded actor reports (UnLoad() clears DefaultLoadPath).
	TMap<ALCCActorBase*, FString> Known;
	for (const FCachedSplat& S : CachedSplats)
	{
		if (S.Actor.IsValid() && !S.Path.IsEmpty())
		{
			Known.Add(S.Actor.Get(), S.Path);
		}
	}

	CachedSplats.Reset();
	for (TActorIterator<ALCCActorBase> It(EditorWorld); It; ++It)
	{
		ALCCActorBase* Actor = *It;
		if (!Actor)
		{
			continue;
		}
		FString Path;
		if (ULCCComponentBase* Comp = Actor->GetLCCComponent())
		{
			Path = Comp->DefaultLoadPath;
		}
		if (Path.IsEmpty())
		{
			if (const FString* Prev = Known.Find(Actor))
			{
				Path = *Prev;
			}
		}
		CachedSplats.Add(FCachedSplat{ Actor, Path });
	}

	int32 WithPaths = 0;
	for (const FCachedSplat& S : CachedSplats)
	{
		WithPaths += S.Path.IsEmpty() ? 0 : 1;
	}
	UE_LOG(LogCoralAUV, Log, TEXT("PIE VRAM guard: cached %d editor-world splat actors (%d load paths)."),
		CachedSplats.Num(), WithPaths);
}

void FReefWatchSimGameModule::UnloadEditorSplats()
{
	int32 Count = 0;
	for (const FCachedSplat& S : CachedSplats)
	{
		if (ALCCActorBase* Actor = S.Actor.Get())
		{
			Actor->UnLoad();
			++Count;
		}
	}
	bUnloadedForPIE = Count > 0;
	UE_LOG(LogCoralAUV, Log, TEXT("PIE VRAM guard: unloaded %d editor-world splat actors for PIE (~2.4 GB)."), Count);
}

void FReefWatchSimGameModule::ReloadEditorSplats()
{
	int32 Count = 0;
	for (const FCachedSplat& S : CachedSplats)
	{
		ALCCActorBase* Actor = S.Actor.Get();
		if (Actor && !S.Path.IsEmpty())
		{
			Actor->Load(S.Path);
			++Count;
		}
	}
	bUnloadedForPIE = false;
	UE_LOG(LogCoralAUV, Log, TEXT("PIE VRAM guard: reload issued for %d editor-world splat actors (async)."), Count);
}

void FReefWatchSimGameModule::OnPreBeginPIE(const bool /*bIsSimulating*/)
{
	if (CVarAutoPIEVram.GetValueOnAnyThread() == 0)
	{
		return;
	}
	// The editor world must still be intact and loaded here: this fires before PIE duplicates it.
	ClearTicker(ReloadTicker);
	CacheEditorSplats();
}

void FReefWatchSimGameModule::OnPostPIEStarted(const bool bIsSimulating)
{
	if (CVarAutoPIEVram.GetValueOnAnyThread() == 0 || bIsSimulating || CachedSplats.Num() == 0)
	{
		return;
	}
	Elapsed = 0.0f;
	ClearTicker(UnloadTicker);
	UnloadTicker = FTSTicker::GetCoreTicker().AddTicker(
		FTickerDelegate::CreateRaw(this, &FReefWatchSimGameModule::TickUnload), kTickPeriod);
}

bool FReefWatchSimGameModule::TickUnload(float Dt)
{
	Elapsed += Dt;

	UWorld* PlayWorld = GEditor ? GEditor->PlayWorld : nullptr;
	if (!PlayWorld)
	{
		// PIE went away before we got there; nothing to do.
		UnloadTicker.Reset();
		return false;
	}

	if (Elapsed < kPIEMinDelay)
	{
		return true;
	}

	// Wait until the PIE world's own splat copies are up, so we never drop the only resident copy.
	int32 Total = 0, Loaded = 0;
	for (TActorIterator<ALCCActorBase> It(PlayWorld); It; ++It)
	{
		++Total;
		if (ULCCComponentBase* Comp = It->GetLCCComponent())
		{
			Loaded += Comp->CheckIfLoaded() ? 1 : 0;
		}
	}

	const bool bReady = (Total > 0 && Loaded == Total);
	if (!bReady && Elapsed < kPIELoadTimeout)
	{
		return true;
	}

	UE_LOG(LogCoralAUV, Log, TEXT("PIE VRAM guard: PIE splats %d/%d loaded after %.1f s%s."),
		Loaded, Total, Elapsed, bReady ? TEXT("") : TEXT(" (timeout)"));
	UnloadEditorSplats();
	UnloadTicker.Reset();
	return false;
}

void FReefWatchSimGameModule::OnEndPIE(const bool /*bIsSimulating*/)
{
	ClearTicker(UnloadTicker);
	if (!bUnloadedForPIE)
	{
		return;
	}
	Elapsed = 0.0f;
	ClearTicker(ReloadTicker);
	ReloadTicker = FTSTicker::GetCoreTicker().AddTicker(
		FTickerDelegate::CreateRaw(this, &FReefWatchSimGameModule::TickReload), kTickPeriod);
}

bool FReefWatchSimGameModule::TickReload(float Dt)
{
	Elapsed += Dt;
	if (Elapsed < kReloadDelay)
	{
		return true;
	}
	ReloadEditorSplats();
	ReloadTicker.Reset();
	return false;
}

#endif // WITH_EDITOR

IMPLEMENT_PRIMARY_GAME_MODULE(FReefWatchSimGameModule, ReefWatchSim, "ReefWatchSim");
