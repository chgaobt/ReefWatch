"""Headless sanity check of the ReefWatchSim Unreal project (read-only; saves nothing).

Run through tools\\check_unreal.bat, which wraps:
    UnrealEditor-Cmd.exe <ReefWatchSim.uproject> -run=pythonscript -script=<this file> -NullRHI

Checks
  1. the AUV map loads
  2. its World Settings GameMode override is AUVGameMode, and that game mode's pawn / HUD
     classes resolve to AUVPawn / AUVHUD; a PlayerStart (PlayerStart_Reef) is present
  3. no missing references: every dependency of every /Game package exists
  4. every LCC/PLY splat actor's DefaultLoadPath resolves to an existing file, through the
     ReefWatchSim/data junctions
Prints one CHECK line per item and CHECK_RESULT PASS|FAIL; raises on FAIL (non-zero exit).
"""
import os

import unreal

MAP = "/Game/Maps/LVL_ReefWatch_AUV"
EXPECT_GM = "/Script/ReefWatchSim.AUVGameMode"
EXPECT_PAWN = "/Script/ReefWatchSim.AUVPawn"
EXPECT_HUD = "/Script/ReefWatchSim.AUVHUD"

content_dir = os.path.abspath(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
project_dir = os.path.abspath(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
rws_root = os.path.abspath(os.path.join(project_dir, "..", ".."))
data_dir = os.path.join(rws_root, "data")

failures = []


def check(ok, what):
    unreal.log("CHECK %s  %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        failures.append(what)
    return ok


# ---- 1. map loads ------------------------------------------------------------------------
world = unreal.EditorLoadingAndSavingUtils.load_map(MAP)
check(world is not None, "map loads: %s" % MAP)
if world is None:
    raise RuntimeError("CHECK_RESULT FAIL (map did not load)")

actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
actors = actor_sub.get_all_level_actors()
unreal.log("CHECK INFO  %d actors in %s" % (len(actors), MAP))

# ---- 2. game mode / pawn / HUD / PlayerStart ----------------------------------------------
gm = world.get_world_settings().get_editor_property("default_game_mode")
gm_path = gm.get_path_name() if gm else None
check(gm_path == EXPECT_GM, "GameMode override = %s (expected %s)" % (gm_path, EXPECT_GM))
if gm:
    cdo = unreal.get_default_object(gm)
    pawn = cdo.get_editor_property("default_pawn_class")
    hud = cdo.get_editor_property("hud_class")
    check(pawn is not None and pawn.get_path_name() == EXPECT_PAWN,
          "GameMode DefaultPawnClass = %s" % (pawn.get_path_name() if pawn else None))
    check(hud is not None and hud.get_path_name() == EXPECT_HUD,
          "GameMode HUDClass = %s" % (hud.get_path_name() if hud else None))
for cls_path in ("/Script/ReefWatchSim.LiveSegComponent", "/Script/ReefWatchSim.HealthMapOverlayActor"):
    check(unreal.load_class(None, cls_path) is not None, "class resolves: %s" % cls_path)

starts = [a for a in actors if isinstance(a, unreal.PlayerStart)]
labels = [a.get_actor_label() for a in starts]
check(len(starts) > 0, "PlayerStart present: %s" % labels)
check(any("PlayerStart_Reef" in l for l in labels), "PlayerStart_Reef present (AUVGameMode prefers it)")

# ---- 3. missing references ---------------------------------------------------------------
ar = unreal.AssetRegistryHelpers.get_asset_registry()
ar.wait_for_completion()
opts = unreal.AssetRegistryDependencyOptions(
    include_soft_package_references=True, include_hard_package_references=True,
    include_searchable_names=False, include_soft_management_references=False,
    include_hard_management_references=False)
game_pkgs = sorted({str(a.package_name) for a in ar.get_assets_by_path("/Game", recursive=True)})
unreal.log("CHECK INFO  /Game packages: %s" % game_pkgs)
missing = []
for pkg in game_pkgs:
    for dep in [str(d) for d in (ar.get_dependencies(unreal.Name(pkg), opts) or [])]:
        if dep.startswith("/Script/"):
            ok = unreal.find_object(None, dep) is not None
        else:
            ok = unreal.EditorAssetLibrary.does_asset_exist(dep) or \
                bool(ar.get_assets_by_package_name(unreal.Name(dep)))
        if not ok:
            missing.append("%s -> %s" % (pkg, dep))
check(not missing, "no missing package references (%d /Game packages scanned)%s"
      % (len(game_pkgs), (": " + "; ".join(missing)) if missing else ""))

# ---- 4. splat tiles through the junctions -------------------------------------------------
lcc = []
for a in actors:
    for comp in a.get_components_by_class(unreal.LCCComponentBase):
        lcc.append((a, comp))
check(len(lcc) > 0, "LCC/PLY splat actors present: %d" % len(lcc))
for a, comp in lcc:
    p = comp.get_editor_property("default_load_path")
    resolved = p if os.path.isabs(p) else os.path.normpath(os.path.join(content_dir, p))
    in_data = os.path.normcase(resolved).startswith(os.path.normcase(data_dir + os.sep))
    real = os.path.realpath(resolved)
    check(os.path.isfile(resolved) and in_data,
          "%s (%s): %s -> %s [real: %s, %.0f MB]" % (
              a.get_actor_label(), a.get_class().get_name(), p, resolved, real,
              os.path.getsize(resolved) / 1e6 if os.path.isfile(resolved) else -1))

if failures:
    unreal.log_error("CHECK_RESULT FAIL (%d): %s" % (len(failures), failures))
    raise RuntimeError("CHECK_RESULT FAIL")
unreal.log("CHECK_RESULT PASS")
