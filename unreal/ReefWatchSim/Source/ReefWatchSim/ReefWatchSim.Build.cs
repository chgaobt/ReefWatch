// ReefWatchSim. Primary game module rules.

using UnrealBuildTool;

public class ReefWatchSim : ModuleRules
{
	public ReefWatchSim(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"InputCore",
			"EnhancedInput",
			"RenderCore",
			"RHI",
			"Sockets",
			"Networking"
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"Projects",
			// Stage B2: MAP_METRICS arrives as UTF-8 JSON in a CSG2 TLV block, and
			// MINIMAP_PNG has to be decoded on the game thread before it can be uploaded
			// to a UTexture2D.
			"Json",
			"ImageWrapper",
			// -autosurvey waits until every splat tile reports loaded (AAUVPawn::TickAutoSurvey).
			"LCC4UnrealRuntime",
			// Start screen, loading screen, pause + settings menus: Slate widgets built in C++
			// (ReefWatchMenu.*); the MoviePlayer shows the loading screen while LoadMap blocks.
			"Slate",
			"SlateCore",
			"MoviePlayer"
		});

		// Editor-only: the PIE VRAM guard in ReefWatchSim.cpp hooks FEditorDelegates
		// (UnrealEd) and unloads / reloads the editor world's LCC4Unreal splat actors around
		// PIE so the 28 M-splat reef is not resident twice on an 8 GB GPU.
		if (Target.bBuildEditor)
		{
			PrivateDependencyModuleNames.AddRange(new string[]
			{
				"UnrealEd"
			});
		}
	}
}
