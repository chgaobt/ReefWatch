// ReefWatchSim. Editor target.

using UnrealBuildTool;
using System.Collections.Generic;

public class ReefWatchSimEditorTarget : TargetRules
{
	public ReefWatchSimEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;

		ExtraModuleNames.AddRange(new string[] { "ReefWatchSim" });
	}
}
