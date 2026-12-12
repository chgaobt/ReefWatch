// ReefWatchSim.

#include "AUVHUD.h"
#include "AUVPawn.h"
#include "AUVPlayerController.h"
#include "CheckpointVideoComponent.h"
#include "LiveSegComponent.h"
#include "ReefWatchSettings.h"
#include "ReefWatchSim.h"

#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "Engine/Texture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "CanvasItem.h"
#include "CanvasTypes.h"
#include "TextureResource.h"
#include "GameFramework/PlayerController.h"
#include "Engine/World.h"
#include "RenderingThread.h"
#include "RHI.h"
#include "GPUProfiler.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace CoralHudPalette
{
	// Must match PROTOCOL.md's palette.
	static const FLinearColor Live = FLinearColor(FColor(0, 200, 80, 255));
	static const FLinearColor Bleached = FLinearColor(FColor(255, 255, 255, 255));
	static const FLinearColor Degraded = FLinearColor(FColor(200, 60, 40, 255));
	static const FLinearColor Other = FLinearColor(FColor(60, 60, 200, 255));

	static const FLinearColor Panel = FLinearColor(0.02f, 0.03f, 0.05f, 0.72f);
	static const FLinearColor Border = FLinearColor(0.10f, 0.85f, 0.75f, 1.0f);
	static const FLinearColor Text = FLinearColor(0.90f, 0.97f, 1.0f, 1.0f);
	static const FLinearColor Warn = FLinearColor(1.0f, 0.25f, 0.15f, 1.0f);

	static const TCHAR* Names[4] = { TEXT("LIVE"), TEXT("BLEACHED"), TEXT("DEGRADED"), TEXT("OTHER") };
	static const FLinearColor* Colors[4] = { &Live, &Bleached, &Degraded, &Other };

	/** The classes of the mask on screen B: 4 health or the model's native classes, with the
	 *  server's names / colours (ULiveSegComponent::UpdateMaskClasses). Frac may be null. */
	struct FMaskTable
	{
		const TArray<FString>* Names = nullptr;
		const TArray<FLinearColor>* Colors = nullptr;
		const TArray<float>* Frac = nullptr;
		int32 Num() const { return Names->Num(); }
	};

	static FMaskTable MaskTable(const ULiveSegComponent* Seg)
	{
		static TArray<FString> HealthNames;
		static TArray<FLinearColor> HealthColors;
		if (HealthNames.Num() == 0)
		{
			ULiveSegComponent::BuiltinClassTable(false, HealthNames, HealthColors);
		}
		FMaskTable T;
		if (Seg && Seg->MaskClassNames.Num() > 0 && Seg->MaskClassNames.Num() == Seg->MaskClassColors.Num())
		{
			T.Names = &Seg->MaskClassNames;
			T.Colors = &Seg->MaskClassColors;
			T.Frac = (Seg->MaskClassFrac.Num() == Seg->MaskClassNames.Num()) ? &Seg->MaskClassFrac : nullptr;
			return T;
		}
		T.Names = &HealthNames;
		T.Colors = &HealthColors;
		T.Frac = (Seg && Seg->ClassFrac.Num() == 4) ? &Seg->ClassFrac : nullptr;
		return T;
	}
}

AAUVHUD::AAUVHUD()
{
	PrimaryActorTick.bCanEverTick = false;
}

void AAUVHUD::CycleMode()
{
	// screens -> mask PIP -> overlay PIP -> full mask -> split -> status only -> screens
	if (Mode == EAUVHudMode::Screens)
	{
		Mode = EAUVHudMode::MaskPip;
	}
	else if (Mode == EAUVHudMode::Hidden)
	{
		Mode = EAUVHudMode::Screens;
	}
	else
	{
		Mode = static_cast<EAUVHudMode>(static_cast<uint8>(Mode) + 1);
	}
}

int32 AAUVHUD::ModeNumber() const
{
	return Mode == EAUVHudMode::Screens ? 0 : static_cast<int32>(Mode) + 1;
}

bool AAUVHUD::MinimapInsetVisible() const
{
	return bMenuRun ? FReefWatchSettings::Get().bMinimapInset : bShowMinimap;
}

void AAUVHUD::SetHealthMapView(bool bOn)
{
	bHealthMapView = bOn;
}

void AAUVHUD::SetMode(EAUVHudMode NewMode)
{
	Mode = NewMode;
}

void AAUVHUD::NotifyCameraChanged(bool bPerceptionView)
{
	CameraToastText = bPerceptionView ? TEXT("CAMERA: PERCEPTION (AUV NOSE)") : TEXT("CAMERA: CHASE");
	CameraToastUntil = FPlatformTime::Seconds() + CameraToastSeconds;
}

void AAUVHUD::NotifyToast(const FString& Text)
{
	CameraToastText = Text;
	CameraToastUntil = FPlatformTime::Seconds() + CameraToastSeconds;
}

void AAUVHUD::ToggleMinimap()
{
	if (bMenuRun)
	{
		// the game keeps this choice in the settings file, like the menu checkbox
		FReefWatchSettings& S = FReefWatchSettings::Get();
		S.bMinimapInset = !S.bMinimapInset;
		S.Save();
		NotifyToast(S.bMinimapInset ? TEXT("HEALTH MAP INSET: ON") : TEXT("HEALTH MAP INSET: OFF"));
		return;
	}
	bShowMinimap = !bShowMinimap;
	NotifyToast(bShowMinimap ? TEXT("HEALTH MAP: ON") : TEXT("HEALTH MAP: OFF"));
}

ULiveSegComponent* AAUVHUD::FindSegComponent(AAUVPawn*& OutPawn) const
{
	OutPawn = nullptr;
	APawn* P = GetOwningPawn();
	if (P == nullptr && PlayerOwner)
	{
		P = PlayerOwner->GetPawn();
	}
	OutPawn = Cast<AAUVPawn>(P);
	if (OutPawn)
	{
		return OutPawn->GetLiveSeg();
	}
	return P ? P->FindComponentByClass<ULiveSegComponent>() : nullptr;
}

FString AAUVHUD::DetectModeText(ULiveSegComponent* Seg) const
{
	if (Seg == nullptr || Seg->bSendOnly)
	{
		return FString();
	}
	FString T;
	switch (Seg->GetDetectMode())
	{
	case ERWDetectMode::Realtime: T = TEXT("REAL TIME"); break;
	case ERWDetectMode::RealtimeMC: T = TEXT("REAL TIME + MOTION COMP"); break;
	default: T = TEXT("SYNCED"); break;
	}
	const FString Link = Seg->StreamStateText();
	if (!Link.IsEmpty() && Link != TEXT("streaming"))
	{
		T += FString::Printf(TEXT(" (%s)"), *Link);
	}
	return T;
}

void AAUVHUD::DrawCameraBadge(float X, float Y, float W, ULiveSegComponent* Seg, float Alpha)
{
	if (Seg == nullptr || Canvas == nullptr)
	{
		return;
	}
	FString Text;
	FLinearColor Col = CoralHudPalette::Border;
	switch (Seg->GetDetectMode())
	{
	case ERWDetectMode::Realtime:
		Text = FString::Printf(TEXT("REAL TIME  ·  mask %.0f ms old (not compensated)"), Seg->MaskAgeMs);
		Col = FLinearColor(1.0f, 0.78f, 0.25f, 1.0f);
		break;
	case ERWDetectMode::RealtimeMC:
		Text = Seg->HasCompensatedMask()
			? FString::Printf(TEXT("MOTION-COMPENSATED  ·  mask %.0f ms old, reprojected"), Seg->MaskAgeMs)
			: FString::Printf(TEXT("MOTION COMP: no posed mask yet  ·  %.0f ms"), Seg->MaskAgeMs);
		Col = FLinearColor(0.45f, 1.0f, 0.55f, 1.0f);
		break;
	default:
		Text = FString::Printf(TEXT("SYNCED  ·  frame %d = mask frame%s"), Seg->CameraFrameId,
			FReefWatchSettings::Get().bMaskOverlayOnCamera ? TEXT(" (overlay)") : TEXT(""));
		break;
	}
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	float TW = 0.f, TH = 0.f;
	const float S = FMath::Clamp(TextScale * 0.9f, 0.7f, 2.0f);
	Canvas->TextSize(Small, Text, TW, TH, S, S);
	const float Pad = 4.0f * TextScale;
	const float BW = FMath::Min(TW + 2.0f * Pad, W - 2.0f * Pad);
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.62f * Alpha), X + Pad, Y + Pad, BW, TH + Pad);
	Col.A = Alpha;
	DrawText(Text, Col, X + 2.0f * Pad, Y + Pad * 1.5f, Small, S, false);
}

void AAUVHUD::DrawLabel(const FString& Text, float X, float Y, const FLinearColor& Color, float Scale)
{
	UFont* Font = HudFont ? HudFont.Get() : (GEngine ? GEngine->GetMediumFont() : nullptr);
	DrawText(Text, Color, X, Y, Font, Scale * TextScale, false);
}

void AAUVHUD::DrawBorder(float X, float Y, float W, float H, const FLinearColor& Color)
{
	const float T = FMath::Max(1.0f, BorderThickness);
	DrawRect(Color, X - T, Y - T, W + 2.0f * T, T);
	DrawRect(Color, X - T, Y + H, W + 2.0f * T, T);
	DrawRect(Color, X - T, Y, T, H);
	DrawRect(Color, X + W, Y, T, H);
}

void AAUVHUD::DrawPanelRGB(float X, float Y, float W, float H, ULiveSegComponent* Seg)
{
	UTextureRenderTarget2D* RT = Seg ? Seg->GetCaptureRT() : nullptr;
	if (RT == nullptr || RT->GetResource() == nullptr || Canvas == nullptr)
	{
		DrawRect(CoralHudPalette::Panel, X, Y, W, H);
		return;
	}

	FCanvasTileItem Tile(FVector2D(X, Y), RT->GetResource(), FVector2D(W, H), FLinearColor::White);
	Tile.BlendMode = SE_BLEND_Opaque;
	Canvas->DrawItem(Tile);
}

void AAUVHUD::DrawPanelMask(float X, float Y, float W, float H, ULiveSegComponent* Seg, bool bOverlayOnRGB)
{
	if (Seg && Seg->bSendOnly)
	{
		DrawStreamingBox(X, Y, W, H, Seg);
		return;
	}
	if (Seg == nullptr || !Seg->bOnline || !Seg->HasMask() || Seg->GetSegTexture() == nullptr
		|| Seg->GetSegTexture()->GetResource() == nullptr || Canvas == nullptr)
	{
		DrawOfflineBox(X, Y, W, H);
		return;
	}

	if (bOverlayOnRGB)
	{
		DrawPanelRGB(X, Y, W, H, Seg);
		FCanvasTileItem Tile(FVector2D(X, Y), Seg->GetSegTexture()->GetResource(), FVector2D(W, H),
			FLinearColor(1.0f, 1.0f, 1.0f, OverlayAlpha));
		Tile.BlendMode = SE_BLEND_Translucent;
		Canvas->DrawItem(Tile);
	}
	else
	{
		FCanvasTileItem Tile(FVector2D(X, Y), Seg->GetSegTexture()->GetResource(), FVector2D(W, H), FLinearColor::White);
		Tile.BlendMode = SE_BLEND_Opaque;
		Canvas->DrawItem(Tile);
	}
}

void AAUVHUD::DrawOfflineBox(float X, float Y, float W, float H)
{
	DrawRect(FLinearColor(0.12f, 0.02f, 0.02f, 0.85f), X, Y, W, H);
	DrawBorder(X, Y, W, H, CoralHudPalette::Warn);

	const FString Line1 = TEXT("SEGMENTATION OFFLINE");
	const FString Line2 = TEXT("start the detection server: tools/start_server.bat");

	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
	float T1W = 0.f, T1H = 0.f, T2W = 0.f, T2H = 0.f;
	if (Canvas)
	{
		Canvas->TextSize(Font, Line1, T1W, T1H, 1.2f * TextScale, 1.2f * TextScale);
		Canvas->TextSize(Font, Line2, T2W, T2H, TextScale, TextScale);
	}

	DrawText(Line1, CoralHudPalette::Warn, X + (W - T1W) * 0.5f, Y + H * 0.5f - T1H, Font, 1.2f * TextScale, false);
	DrawText(Line2, FLinearColor(1.0f, 0.75f, 0.7f, 1.0f), X + (W - T2W) * 0.5f, Y + H * 0.5f + 4.0f, Font, TextScale, false);
}

void AAUVHUD::DrawStreamingBox(float X, float Y, float W, float H, ULiveSegComponent* Seg)
{
	const bool bUp = Seg->bOnline;
	DrawRect(FLinearColor(0.01f, 0.05f, 0.07f, 0.85f), X, Y, W, H);
	DrawBorder(X, Y, W, H, bUp ? CoralHudPalette::Border : CoralHudPalette::Warn);

	const FString Line1 = bUp
		? FString::Printf(TEXT("STREAMING TO %s:%d · %.0f fps sent"), *Seg->ServerHost, Seg->ServerPort, Seg->SentFps)
		: FString::Printf(TEXT("CONNECTING TO %s:%d ..."), *Seg->ServerHost, Seg->ServerPort);
	const FString Line2 = TEXT("send-only: detection + health map run on the board");
	const FString Line3 = FString::Printf(TEXT("%d frames sent   %d dropped   %dx%d @ %.0f Hz + pose"),
		Seg->FramesSent, Seg->DroppedFrames, Seg->CaptureWidth, Seg->CaptureHeight, Seg->CaptureHz);

	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	float W1 = 0.f, H1 = 0.f, W2 = 0.f, H2 = 0.f, W3 = 0.f, H3 = 0.f;
	if (Canvas)
	{
		Canvas->TextSize(Font, Line1, W1, H1, 1.2f * TextScale, 1.2f * TextScale);
		Canvas->TextSize(Small, Line2, W2, H2, TextScale, TextScale);
		Canvas->TextSize(Small, Line3, W3, H3, TextScale, TextScale);
	}
	const float Top = Y + (H - (H1 + H2 + H3 + 12.0f)) * 0.5f;
	DrawText(Line1, bUp ? CoralHudPalette::Border : CoralHudPalette::Warn, X + (W - W1) * 0.5f, Top, Font,
		1.2f * TextScale, false);
	DrawText(Line2, CoralHudPalette::Text, X + (W - W2) * 0.5f, Top + H1 + 6.0f, Small, TextScale, false);
	DrawText(Line3, FLinearColor(0.62f, 0.78f, 0.85f, 1.0f), X + (W - W3) * 0.5f, Top + H1 + H2 + 12.0f, Small,
		TextScale, false);
}

void AAUVHUD::DrawLegend(float X, float Y)
{
	UFont* Font = GEngine ? GEngine->GetSmallFont() : nullptr;
	const float ChipSize = 10.0f * TextScale;
	float Cursor = X;

	for (int32 i = 0; i < 4; ++i)
	{
		DrawRect(*CoralHudPalette::Colors[i], Cursor, Y + 2.0f * TextScale, ChipSize, ChipSize);
		const FString Name = CoralHudPalette::Names[i];
		DrawText(Name, CoralHudPalette::Text, Cursor + ChipSize + 4.0f * TextScale, Y, Font, TextScale, false);

		float TW = 0.f, TH = 0.f;
		if (Canvas)
		{
			Canvas->TextSize(Font, Name, TW, TH, TextScale, TextScale);
		}
		Cursor += ChipSize + (8.0f + 14.0f) * TextScale + TW;
	}
}

void AAUVHUD::DrawClassBars(float X, float Y, float W, ULiveSegComponent* Seg)
{
	const float BarH = 10.0f * TextScale;
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.6f), X, Y, W, BarH);

	const CoralHudPalette::FMaskTable T = CoralHudPalette::MaskTable(Seg);
	if (Seg == nullptr || T.Frac == nullptr)
	{
		return;
	}
	const TArray<float>& F = *T.Frac;
	const int32 N = T.Num();

	float Total = 0.0f;
	for (int32 i = 0; i < N; ++i)
	{
		Total += FMath::Max(0.0f, F[i]);
	}
	if (Total <= KINDA_SMALL_NUMBER)
	{
		return;
	}

	float Cursor = X;
	for (int32 i = 0; i < N; ++i)
	{
		const float Frac = FMath::Max(0.0f, F[i]) / Total;
		const float SegW = W * Frac;
		if (SegW > 0.5f)
		{
			DrawRect((*T.Colors)[i], Cursor, Y, SegW, BarH);
		}
		Cursor += SegW;
	}

	// "LIVE 40%  BLEACHED 3%  ..." in the mask's own classes, shrunk to the bar's width
	UFont* Font = GEngine ? GEngine->GetSmallFont() : nullptr;
	FString Pct;
	for (int32 i = 0; i < N; ++i)
	{
		Pct += FString::Printf(TEXT("%s%s %.0f%%"), i ? TEXT("  ") : TEXT(""), *(*T.Names)[i], F[i] * 100.0f);
	}
	float TW = 0.f, TH = 0.f;
	if (Canvas)
	{
		Canvas->TextSize(Font, Pct, TW, TH, 1.0f, 1.0f);
	}
	const float Scale = (TW > 0.0f) ? FMath::Clamp(W / TW, 0.6f, TextScale) : TextScale;
	DrawText(Pct, CoralHudPalette::Text, X, Y + BarH + 2.0f, Font, Scale, false);
}

void AAUVHUD::DrawMinimap(ULiveSegComponent* Seg, float BottomInset)
{
	if (Canvas == nullptr)
	{
		return;
	}

	const float SW = Canvas->SizeX;
	const float SH = Canvas->SizeY;

	// BOTTOM-LEFT, square. The segmentation inset is bottom-right (CPP_MODULE section 6), so
	// the two never fight; PipMargin / BorderThickness / the plate colours are shared with it.
	const float Side = SH * FMath::Clamp(MinimapScale, 0.1f, 0.8f);
	const float X = PipMargin;
	const float Y = SH - PipMargin - BottomInset - Side;

	UFont* SmallFont = GEngine ? GEngine->GetSmallFont() : nullptr;
	const float LabelH = 18.0f * TextScale;
	const float LineH = 14.0f * TextScale;
	const float LegendH = 16.0f * TextScale;

	// ---- stats + title plate, directly above the map --------------------------------
	TArray<FString> Lines;
	const FAUVMapMetrics* M = Seg ? &Seg->MapMetrics : nullptr;
	const bool bMapOff = (Seg == nullptr) || !Seg->bMapEnabled;

	if (bDrawMapStats)
	{
		MapStatLines(Seg, Lines);
	}

	const float StatsH = Lines.Num() * LineH;
	const float PlateTop = Y - LabelH - StatsH - LegendH - 8.0f;
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.55f), X, PlateTop, Side, LabelH + StatsH + LegendH + 8.0f);

	DrawLabel(TEXT("REEF HEALTH MAP (2.5D)"), X + 6.0f, PlateTop + 2.0f, CoralHudPalette::Text, 1.0f);
	float Cursor = PlateTop + LabelH + 2.0f;
	for (const FString& L : Lines)
	{
		DrawText(L, FLinearColor(0.78f, 0.88f, 0.95f, 1.0f), X + 6.0f, Cursor, SmallFont, TextScale, false);
		Cursor += LineH;
	}
	DrawLegend(X + 6.0f, Cursor);

	// ---- the map itself --------------------------------------------------------------
	UTexture2D* Minimap = Seg ? Seg->GetMinimapTexture() : nullptr;
	// A dark ground behind the map: the minimap's alpha is 0 on unsurveyed reef, so without
	// this the un-flown part of the plot would composite onto whatever is behind the HUD.
	DrawRect(FLinearColor(0.02f, 0.04f, 0.05f, 0.88f), X, Y, Side, Side);

	if (Minimap != nullptr && Minimap->GetResource() != nullptr && Seg && Seg->HasMinimap())
	{
		FCanvasTileItem Tile(FVector2D(X, Y), Minimap->GetResource(), FVector2D(Side, Side),
			FLinearColor::White);
		// OPAQUE, deliberately. The minimap's alpha is 0 on unsurveyed cells - that is what
		// the WORLD overlay wants (the plane must not paint reef the AUV has not looked at),
		// but the RGB underneath is fully drawn: the ortho reef background, the north tick,
		// the flown path, the GT outline and the agent triangle are all there. Compositing
		// this inset translucently threw every one of them away wherever the map was still
		// unsurveyed, so at the start of a run the HUD panel was simply blank and the agent
		// marker only appeared once it had flown over itself.
		Tile.BlendMode = SE_BLEND_Opaque;
		Canvas->DrawItem(Tile);
	}
	else
	{
		const FString Msg = bMapOff ? TEXT("MAP OFF") : TEXT("NO MAP YET");
		float TW = 0.f, TH = 0.f;
		Canvas->TextSize(SmallFont, Msg, TW, TH, TextScale, TextScale);
		DrawText(Msg, FLinearColor(0.6f, 0.7f, 0.8f, 1.0f),
			X + (Side - TW) * 0.5f, Y + Side * 0.5f - TH * 0.5f, SmallFont, TextScale, false);
	}

	const bool bMapLive = (M != nullptr && M->bValid && !bMapOff);
	DrawBorder(X, Y, Side, Side, bMapLive ? CoralHudPalette::Border : CoralHudPalette::Warn);

	// North tick reminder: the minimap is north-up, world +X is up, +Y is right.
	DrawText(TEXT("+X up  +Y right   [H] hide  [N] reset  [B] world overlay"),
		FLinearColor(0.62f, 0.75f, 0.82f, 1.0f), X, Y + Side + 3.0f, SmallFont,
		TextScale * 0.95f, false);
}

void AAUVHUD::MapStatLines(ULiveSegComponent* Seg, TArray<FString>& Lines) const
{
	const FAUVMapMetrics* M = Seg ? &Seg->MapMetrics : nullptr;
	if (Seg == nullptr || !Seg->bMapEnabled)
	{
		Lines.Add(TEXT("map disabled (bMapEnabled = false)"));
	}
	else if (M == nullptr || !M->bValid)
	{
		Lines.Add(Seg->bProtocolV2Active
			? TEXT("waiting for the first MAP_METRICS...")
			: TEXT("server is CSEG v1 - no health map"));
	}
	else
	{
		Lines.Add(FString::Printf(TEXT("SURVEYED  %.1f m2   coverage %.0f%%"),
			M->SurveyedAreaM2, M->CoverageFraction * 100.0f));
		Lines.Add(FString::Printf(TEXT("BLEACHED  %.2f m2   %.1f%% of surveyed"),
			M->BleachedAreaM2, M->BleachedFraction * 100.0f));
		if (M->ClassAreaM2.Num() >= 4)
		{
			Lines.Add(FString::Printf(TEXT("LIVE %.1f   DEGR %.1f   OTHER %.1f m2"),
				M->ClassAreaM2[0], M->ClassAreaM2[2], M->ClassAreaM2[3]));
		}
		if (M->bHasGroundTruth)
		{
			Lines.Add(FString::Printf(TEXT("vs GT:  IoU %.3f   P %.3f   R %.3f"),
				M->GtIoU, M->GtPrecision, M->GtRecall));
		}
	}
}

void AAUVHUD::DrawScreenPlaceholder(float X, float Y, float W, float H, const FString& Text, float Alpha)
{
	DrawRect(FLinearColor(0.02f, 0.05f, 0.07f, 0.85f * Alpha), X, Y, W, H);
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	float TW = 0.f, TH = 0.f;
	if (Canvas)
	{
		Canvas->TextSize(Small, Text, TW, TH, TextScale, TextScale);
	}
	DrawText(Text, FLinearColor(0.62f, 0.75f, 0.82f, Alpha), X + (W - TW) * 0.5f, Y + (H - TH) * 0.5f, Small, TextScale, false);
}

void AAUVHUD::DrawLegendFit(float X, float Y, float MaxW, float Alpha, ULiveSegComponent* Seg)
{
	UFont* Font = GEngine ? GEngine->GetSmallFont() : nullptr;
	// the mask's classes: 4 health or the model's native ones, as the server answered
	const CoralHudPalette::FMaskTable Tab = CoralHudPalette::MaskTable(Seg);
	const int32 N = Tab.Num();
	// measure at full scale, shrink to fit narrow screens (7 classes need more room)
	float Total = 0.0f;
	TArray<float, TInlineAllocator<16>> Widths;
	Widths.SetNumZeroed(N);
	for (int32 i = 0; i < N; ++i)
	{
		float TH = 0.f;
		if (Canvas)
		{
			Canvas->TextSize(Font, (*Tab.Names)[i], Widths[i], TH, 1.0f, 1.0f);
		}
		Total += 10.0f + 4.0f + Widths[i] + 12.0f;
	}
	const float Scale = FMath::Clamp(MaxW / FMath::Max(Total, 1.0f), 0.5f, TextScale);
	float Cursor = X;
	for (int32 i = 0; i < N; ++i)
	{
		FLinearColor Chip = (*Tab.Colors)[i];
		Chip.A = Alpha;
		DrawRect(Chip, Cursor, Y + 2.0f * Scale, 10.0f * Scale, 10.0f * Scale);
		FLinearColor T = CoralHudPalette::Text;
		T.A = Alpha;
		DrawText((*Tab.Names)[i], T, Cursor + 14.0f * Scale, Y, Font, Scale, false);
		Cursor += (10.0f + 4.0f + Widths[i] + 12.0f) * Scale;
	}
}

float AAUVHUD::DrawScreens(ULiveSegComponent* Seg, bool bPreview, float TopLeftInset)
{
	if (Canvas == nullptr)
	{
		return 0.0f;
	}
	const FReefWatchSettings& Set = FReefWatchSettings::Get();
	if (Seg)
	{
		Seg->bWantCameraTexture = Set.Camera.bEnabled;   // screen A needs the readback copy
	}
	const float SW = Canvas->SizeX;
	const float SH = Canvas->SizeY;
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	float Used[4] = { 0.f, 0.f, 0.f, 0.f };              // stacked height per corner

	for (int32 k = 0; k < 2; ++k)
	{
		const bool bCam = (k == 0);
		const FRWScreenSettings& S = bCam ? Set.Camera : Set.Mask;
		if (!S.bEnabled)
		{
			continue;
		}
		const float A = FMath::Clamp(S.Opacity, FRWScreenSettings::MinOpacity, 1.0f);
		const float W = SW * FMath::Clamp(S.Size, FRWScreenSettings::MinSize, FRWScreenSettings::MaxSize);
		const float H = W * 9.0f / 16.0f;
		const float TitleH = 18.0f * TextScale;
		const float LegendH = bCam ? 0.0f : 16.0f * TextScale;
		const float BarH = (bCam || bPreview) ? 0.0f : 5.0f * TextScale;
		const float BlockH = TitleH + H + BarH + LegendH;
		const int32 C = static_cast<int32>(S.Corner);
		const bool bLeft = (S.Corner == ERWCorner::BottomLeft || S.Corner == ERWCorner::TopLeft);
		const bool bTop = (S.Corner == ERWCorner::TopLeft || S.Corner == ERWCorner::TopRight);
		const float X = bLeft ? PipMargin : SW - PipMargin - W;
		const float Y = bTop ? ((S.Corner == ERWCorner::TopLeft ? TopLeftInset : PipMargin) + Used[C])
			: (SH - PipMargin - Used[C] - BlockH);
		Used[C] += BlockH + PipMargin;

		// title strip
		const bool bLive = Seg && (bCam ? Seg->GetCameraTexture() != nullptr : (Seg->bOnline && Seg->HasMask()));
		FString Title;
		const bool bMaskLive = Seg && !bPreview && !Seg->bSendOnly && Seg->bOnline && Seg->HasMask();
		if (bCam)
		{
			Title = Seg ? FString::Printf(TEXT("A  CAMERA   %dx%d @ %.0f Hz"), Seg->CaptureWidth, Seg->CaptureHeight, Seg->CaptureHz)
				: FString(TEXT("A  CAMERA"));
			if (bMaskLive && Seg->IsRealtimeDisplay())
			{
				Title = FString::Printf(TEXT("A  LIVE CAMERA + NEWEST MASK   %.0f ms"), Seg->MaskAgeMs);
			}
			else if (bMaskLive)
			{
				Title = FString::Printf(TEXT("A  CAMERA   frame %d (the mask's)"), Seg->CameraFrameId);
			}
		}
		else if (Seg && Seg->bSendOnly)
		{
			Title = TEXT("B  MODEL MASK   (send-only: on the board)");
		}
		else if (Seg && Seg->bOnline && Seg->IsRealtimeDisplay())
		{
			Title = FString::Printf(TEXT("B  NEWEST MASK   %.1f fps   %.0f ms old"), Seg->SegFps, Seg->MaskAgeMs);
		}
		else
		{
			Title = (Seg && Seg->bOnline) ? FString::Printf(TEXT("B  MODEL MASK   %.1f fps   %.0f ms"), Seg->SegFps, Seg->TextureAgeMs)
				: FString(TEXT("B  MODEL MASK   offline"));
		}
		DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.62f * A), X, Y, W, TitleH);
		FLinearColor TitleColor = CoralHudPalette::Text;
		TitleColor.A = A;
		DrawText(Title, TitleColor, X + 6.0f, Y + 2.0f, Small, TextScale, false);
		if (!bCam && Seg && !Seg->bSendOnly && !bPreview)
		{
			// where the masks come from (SERVER_INFO name, else the address), right-aligned
			const FString Src = Seg->ServerName.IsEmpty() ? FString::Printf(TEXT("%s:%d"), *Seg->ServerHost, Seg->ServerPort)
				: Seg->ServerName;
			float TW0 = 0.f, TH0 = 0.f, TW1 = 0.f, TH1 = 0.f;
			Canvas->TextSize(Small, Title, TW0, TH0, TextScale, TextScale);
			Canvas->TextSize(Small, Src, TW1, TH1, TextScale, TextScale);
			if (TW0 + TW1 + 24.0f < W)
			{
				FLinearColor SrcColor(0.55f, 0.95f, 0.85f, A);
				DrawText(Src, SrcColor, X + W - TW1 - 6.0f, Y + 2.0f, Small, TextScale, false);
			}
		}

		// image
		const float IY = Y + TitleH;
		const ESimpleElementBlendMode Blend = (A >= 0.99f) ? SE_BLEND_Opaque : SE_BLEND_Translucent;
		if (bCam)
		{
			UTexture2D* Tex = Seg ? Seg->GetCameraTexture() : nullptr;
			if (Tex && Tex->GetResource())
			{
				FCanvasTileItem Tile(FVector2D(X, IY), Tex->GetResource(), FVector2D(W, H), FLinearColor(1.0f, 1.0f, 1.0f, A));
				Tile.BlendMode = Blend;
				Canvas->DrawItem(Tile);
				if (bMaskLive)
				{
					// Detection display: synced = optional overlay (same frame, lines up); real time =
					// the newest mask over the live frame (offset by its age); motion compensated =
					// the newest mask reprojected to this frame's pose.
					UTexture2D* Ov = nullptr;
					switch (Seg->GetDetectMode())
					{
					case ERWDetectMode::Realtime: Ov = Seg->GetSegTexture(); break;
					case ERWDetectMode::RealtimeMC: Ov = Seg->HasCompensatedMask() ? Seg->CompensatedTexture.Get() : nullptr; break;
					default: Ov = Set.bMaskOverlayOnCamera ? Seg->GetSegTexture() : nullptr; break;
					}
					if (Ov && Ov->GetResource())
					{
						FCanvasTileItem OvTile(FVector2D(X, IY), Ov->GetResource(), FVector2D(W, H),
							FLinearColor(1.0f, 1.0f, 1.0f, OverlayAlpha * A));
						OvTile.BlendMode = SE_BLEND_Translucent;
						Canvas->DrawItem(OvTile);
					}
					DrawCameraBadge(X, IY, W, Seg, A);
				}
			}
			else
			{
				DrawScreenPlaceholder(X, IY, W, H, bPreview ? TEXT("SCREEN A: CAMERA VIEW") : TEXT("waiting for the first frame"), A);
			}
		}
		else if (Seg && Seg->bSendOnly)
		{
			DrawStreamingBox(X, IY, W, H, Seg);
		}
		else if (Seg && Seg->bOnline && Seg->HasMask() && Seg->GetSegTexture() && Seg->GetSegTexture()->GetResource())
		{
			FCanvasTileItem Tile(FVector2D(X, IY), Seg->GetSegTexture()->GetResource(), FVector2D(W, H), FLinearColor(1.0f, 1.0f, 1.0f, A));
			Tile.BlendMode = Blend;
			Canvas->DrawItem(Tile);
		}
		else if (bPreview)
		{
			DrawScreenPlaceholder(X, IY, W, H, TEXT("SCREEN B: MODEL MASK"), A);
		}
		else
		{
			DrawOfflineBox(X, IY, W, H);
		}
		FLinearColor BorderColor = bLive || bPreview ? CoralHudPalette::Border : CoralHudPalette::Warn;
		BorderColor.A = A;
		DrawBorder(X, IY, W, H, BorderColor);

		if (!bCam)
		{
			float LY = IY + H;
			if (BarH > 0.0f)
			{
				// class shares of this mask (4 health or native), as a thin bar under it
				DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.6f * A), X, LY, W, BarH);
				const CoralHudPalette::FMaskTable Tab = CoralHudPalette::MaskTable(Seg);
				const int32 NC = (Seg && Tab.Frac) ? Tab.Num() : 0;
				float Total = 0.0f;
				for (int32 i = 0; i < NC; ++i)
				{
					Total += FMath::Max(0.0f, (*Tab.Frac)[i]);
				}
				float Cursor = X;
				for (int32 i = 0; Total > KINDA_SMALL_NUMBER && i < NC; ++i)
				{
					const float SegW = W * FMath::Max(0.0f, (*Tab.Frac)[i]) / Total;
					FLinearColor Col = (*Tab.Colors)[i];
					Col.A = A;
					DrawRect(Col, Cursor, LY, SegW, BarH);
					Cursor += SegW;
				}
				LY += BarH;
			}
			DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.62f * A), X, LY, W, LegendH);
			DrawLegendFit(X + 6.0f, LY + 1.0f, W - 12.0f, A, Seg);
		}
	}
	return Used[static_cast<int32>(ERWCorner::BottomLeft)];
}

float AAUVHUD::DrawCompactStatus(ULiveSegComponent* Seg, AAUVPawn* Pawn)
{
	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	FString L1;
	if (Seg && Seg->bSendOnly)
	{
		L1 = FString::Printf(TEXT("SEND-ONLY -> %s:%d  %.0f fps sent"), *Seg->ServerHost, Seg->ServerPort, Seg->SentFps);
	}
	else if (Seg && Seg->bOnline)
	{
		L1 = Seg->IsRealtimeDisplay()
			? FString::Printf(TEXT("DETECTION %.1f fps   %s   mask %.0f ms old"), Seg->SegFps, *DetectModeText(Seg), Seg->MaskAgeMs)
			: FString::Printf(TEXT("DETECTION %.1f fps   E2E %.0f ms   %s"), Seg->SegFps, Seg->TextureAgeMs, *DetectModeText(Seg));
		L1 += FString::Printf(TEXT("   masks: %s"), *Seg->SourceLabel());
	}
	else
	{
		L1 = TEXT("DETECTION OFFLINE");
	}
	if (Pawn)
	{
		L1 += FString::Printf(TEXT("   |   %.0f cm/s   depth %.1f m%s"), Pawn->GetSpeedCmS(), -Pawn->GetActorLocation().Z * 0.01f,
			Pawn->bAutopilot ? TEXT("   AUTOPILOT") : TEXT(""));
	}
	FString L2 = TEXT("[Esc] menu + controls   [Tab] health map   [P] autopilot   [K] video checkpoint   [C] camera   [M] layout");
	if (bDrawPerfLine)
	{
		L2 += FString::Printf(TEXT("   |   %.0f fps"), ShownFps);
	}
	// board-driven survey: "BOARD NAV  SURVEY_PATCH  4/9  seq 7"
	const FString L3 = Pawn ? Pawn->BoardNavStatusText() : FString();
	float W1 = 0.f, H1 = 0.f, W2 = 0.f, H2 = 0.f, W3 = 0.f, H3 = 0.f;
	if (Canvas)
	{
		Canvas->TextSize(Font, L1, W1, H1, TextScale, TextScale);
		Canvas->TextSize(Small, L2, W2, H2, TextScale, TextScale);
		if (!L3.IsEmpty())
		{
			Canvas->TextSize(Small, L3, W3, H3, TextScale, TextScale);
		}
	}
	const float Pad = 6.0f * TextScale;
	const float PlateH = H1 + H2 + 2.5f * Pad + (L3.IsEmpty() ? 0.0f : H3 + Pad * 0.5f);
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.55f), 8.0f, 8.0f, FMath::Max3(W1, W2, W3) + 16.0f + 2.0f * Pad, PlateH);
	const bool bGood = Seg && Seg->bOnline;
	DrawText(L1, bGood ? CoralHudPalette::Text : CoralHudPalette::Warn, 16.0f, 8.0f + Pad, Font, TextScale, false);
	DrawText(L2, FLinearColor(0.62f, 0.78f, 0.85f, 1.0f), 16.0f, 8.0f + Pad + H1 + Pad * 0.5f, Small, TextScale, false);
	if (!L3.IsEmpty())
	{
		DrawText(L3, FLinearColor(1.0f, 0.85f, 0.35f, 1.0f), 16.0f, 8.0f + Pad + H1 + H2 + Pad, Small, TextScale, false);
	}
	return 8.0f + PlateH;
}

void AAUVHUD::DrawHealthMapView(ULiveSegComponent* Seg)
{
	if (Canvas == nullptr)
	{
		return;
	}
	const float SW = Canvas->SizeX;
	const float SH = Canvas->SizeY;
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	DrawRect(FLinearColor(0.0f, 0.01f, 0.02f, 0.70f), 0.0f, 0.0f, SW, SH);

	const float Side = FMath::Min(SH * 0.74f, SW * 0.55f);
	const float X = SW * 0.5f - Side * 0.62f;
	const float Y = (SH - Side) * 0.5f + 12.0f * TextScale;
	DrawLabel(TEXT("REEF HEALTH MAP (2.5D)"), X, Y - 26.0f * TextScale, CoralHudPalette::Text, 1.2f);
	DrawRect(FLinearColor(0.02f, 0.04f, 0.05f, 0.95f), X, Y, Side, Side);
	UTexture2D* Minimap = Seg ? Seg->GetMinimapTexture() : nullptr;
	if (Minimap && Minimap->GetResource() && Seg->HasMinimap())
	{
		FCanvasTileItem Tile(FVector2D(X, Y), Minimap->GetResource(), FVector2D(Side, Side), FLinearColor::White);
		Tile.BlendMode = SE_BLEND_Opaque;              // see DrawMinimap: the RGB under alpha 0 is drawn
		Canvas->DrawItem(Tile);
	}
	else
	{
		const FString Msg = TEXT("NO MAP YET - fly over the reef (or press P for the survey autopilot)");
		float TW = 0.f, TH = 0.f;
		Canvas->TextSize(Small, Msg, TW, TH, TextScale, TextScale);
		DrawText(Msg, FLinearColor(0.6f, 0.7f, 0.8f, 1.0f), X + (Side - TW) * 0.5f, Y + Side * 0.5f, Small, TextScale, false);
	}
	DrawBorder(X, Y, Side, Side, CoralHudPalette::Border);

	// numbers and legend to the right of the map
	TArray<FString> Lines;
	MapStatLines(Seg, Lines);
	float TX = X + Side + 24.0f * TextScale;
	float TY = Y;
	for (const FString& L : Lines)
	{
		DrawText(L, CoralHudPalette::Text, TX, TY, Small, TextScale * 1.15f, false);
		TY += 20.0f * TextScale;
	}
	TY += 12.0f * TextScale;
	for (int32 i = 0; i < 4; ++i)
	{
		DrawRect(*CoralHudPalette::Colors[i], TX, TY + 2.0f * TextScale, 12.0f * TextScale, 12.0f * TextScale);
		DrawText(CoralHudPalette::Names[i], CoralHudPalette::Text, TX + 18.0f * TextScale, TY, Small, TextScale * 1.1f, false);
		TY += 20.0f * TextScale;
	}
	TY += 12.0f * TextScale;
	DrawText(TEXT("north up: +X up, +Y right"), FLinearColor(0.62f, 0.75f, 0.82f, 1.0f), TX, TY, Small, TextScale, false);
	TY += 18.0f * TextScale;
	DrawText(TEXT("[Tab] or [Esc] close   [N] reset   [B] overlay on the reef"), FLinearColor(0.62f, 0.75f, 0.82f, 1.0f), TX, TY, Small, TextScale, false);
}

void AAUVHUD::DrawCheckpointView(ULiveSegComponent* Seg, const UCheckpointVideoComponent* Cp, float Top)
{
	if (Canvas == nullptr || Cp == nullptr)
	{
		return;
	}
	if (Seg)
	{
		Seg->bWantCameraTexture = true;           // the clip frames reach CameraTexture through screen A's ring
	}
	const float SW = Canvas->SizeX;
	const float SH = Canvas->SizeY;
	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
	UFont* Small = GEngine ? GEngine->GetSmallFont() : nullptr;
	const float Pad = 8.0f * TextScale;
	const bool bMasks = Seg && !Seg->bSendOnly;
	const bool bClipMask = bMasks && Seg->HasClipMask();

	// ---- banner ------------------------------------------------------------------------
	const FString Where = Cp->GetClipLocation().IsEmpty() ? FString() : FString::Printf(TEXT("  (%s)"), *Cp->GetClipLocation());
	const FString L1 = Cp->IsOnDemand()
		? FString::Printf(TEXT("VIDEO CHECKPOINT  (on demand, K #%d)   %s%s"), Cp->GetCheckpointNumber(), *Cp->GetClipName(), *Where)
		: FString::Printf(TEXT("VIDEO CHECKPOINT %d/%d   %s%s"), Cp->GetCheckpointNumber(), Cp->GetCheckpointCount(), *Cp->GetClipName(), *Where);
	const float Fps = FMath::Max(Cp->GetClipFps(), 1.0f);
	FString L2 = FString::Printf(TEXT("frame %d/%d   %.1f / %.1f s @ %.0f fps   |   "), Cp->GetFrameShown(), Cp->GetFrameCount(),
		Cp->GetFrameShown() / Fps, Cp->GetFrameCount() / Fps, Fps);
	if (!bMasks)
	{
		L2 += Seg && Seg->bSendOnly ? TEXT("send-only: detection runs on the board") : TEXT("no detection");
	}
	else
	{
		L2 += FString::Printf(TEXT("%d masks back   %.1f fps   mask %.0f ms old   %s"), Cp->GetFramesAnswered(), Seg->SegFps,
			Seg->MaskAgeMs, Cp->IsDraining() ? TEXT("(waiting for the last replies)") : TEXT(""));
	}
	const FString L3 = TEXT("Video checkpoint - not added to the health map.  The survey resumes when the clip ends  [K skips]");
	// the frames that are real labelled photos: their score against the Baseline labels (or the wait)
	const FString L4 = Cp->GetScoreLine();
	float W1 = 0.f, H1 = 0.f, W2 = 0.f, H2 = 0.f, W3 = 0.f, H3 = 0.f, W4 = 0.f, H4 = 0.f;
	Canvas->TextSize(Font, L1, W1, H1, 1.2f * TextScale, 1.2f * TextScale);
	Canvas->TextSize(Small, L2, W2, H2, TextScale, TextScale);
	Canvas->TextSize(Small, L3, W3, H3, TextScale, TextScale);
	if (!L4.IsEmpty())
	{
		Canvas->TextSize(Small, L4, W4, H4, TextScale, TextScale);
	}
	const float BW = FMath::Max(FMath::Max3(W1, W2, W3), W4) + 2.0f * Pad;
	const float BH = H1 + H2 + H3 + 3.0f * Pad + (L4.IsEmpty() ? 0.0f : H4 + Pad * 0.5f);
	const float BX = (SW - BW) * 0.5f;
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.72f), BX, Top, BW, BH);
	DrawRect(FLinearColor(1.0f, 0.72f, 0.10f, 1.0f), BX, Top, BW, 3.0f * TextScale);
	float Y = Top + Pad;
	DrawText(L1, FLinearColor(1.0f, 0.85f, 0.35f, 1.0f), (SW - W1) * 0.5f, Y, Font, 1.2f * TextScale, false);
	Y += H1 + Pad * 0.5f;
	DrawText(L2, CoralHudPalette::Text, (SW - W2) * 0.5f, Y, Small, TextScale, false);
	Y += H2 + Pad * 0.5f;
	DrawText(L3, FLinearColor(1.0f, 0.72f, 0.35f, 1.0f), (SW - W3) * 0.5f, Y, Small, TextScale, false);
	if (!L4.IsEmpty())
	{
		Y += H3 + Pad * 0.5f;
		DrawText(L4, FLinearColor(0.55f, 1.0f, 0.75f, 1.0f), (SW - W4) * 0.5f, Y, Small, TextScale, false);
	}

	// ---- the clip at its own aspect, the mask over it like the live overlay ----------------
	const float Gap = 6.0f * TextScale;
	const float BelowH = 10.0f * TextScale + 18.0f * TextScale + 16.0f * TextScale + 2.0f * Gap;   // bar + its % line + legend
	const float PanelTop = Top + BH + PipMargin;
	const float CW = static_cast<float>(FMath::Max(Cp->GetClipWidth(), 1));
	const float CH = static_cast<float>(FMath::Max(Cp->GetClipHeight(), 1));
	const float MaxW = SW * 0.62f;
	const float MaxH = FMath::Max(SH - PanelTop - PipMargin - BelowH, 64.0f);
	const float PW = FMath::Min(MaxW, MaxH * CW / CH);
	const float PH = PW * CH / CW;
	const float PX = (SW - PW) * 0.5f;
	const float PY = PanelTop;

	UTexture2D* Tex = Seg ? Seg->GetCameraTexture() : nullptr;
	const bool bFrame = Tex && Tex->GetResource() && Tex->GetSizeX() == Cp->GetClipWidth() && Tex->GetSizeY() == Cp->GetClipHeight();
	if (bFrame)
	{
		FCanvasTileItem Tile(FVector2D(PX, PY), Tex->GetResource(), FVector2D(PW, PH), FLinearColor::White);
		Tile.BlendMode = SE_BLEND_Opaque;
		Canvas->DrawItem(Tile);
		UTexture2D* Mask = bClipMask ? Seg->GetSegTexture() : nullptr;
		if (Mask && Mask->GetResource())
		{
			FCanvasTileItem Ov(FVector2D(PX, PY), Mask->GetResource(), FVector2D(PW, PH), FLinearColor(1.0f, 1.0f, 1.0f, OverlayAlpha));
			Ov.BlendMode = SE_BLEND_Translucent;
			Canvas->DrawItem(Ov);
		}
	}
	else
	{
		DrawScreenPlaceholder(PX, PY, PW, PH, TEXT("loading the clip"), 1.0f);
	}
	DrawBorder(PX, PY, PW, PH, FLinearColor(1.0f, 0.72f, 0.10f, 1.0f));
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.62f), PX, PY, PW, 18.0f * TextScale);
	DrawText(FString::Printf(TEXT("CLIP %dx%d%s"), Cp->GetClipWidth(), Cp->GetClipHeight(),
		bClipMask ? *FString::Printf(TEXT("  +  MODEL MASK (%s)"), *Seg->SourceLabel()) : (bMasks ? TEXT("  -  waiting for the first mask") : TEXT(""))),
		CoralHudPalette::Text, PX + 6.0f, PY + 2.0f, Small, TextScale, false);

	// class shares of the newest clip mask (4 health or native), then the legend
	float BY = PY + PH + Gap;
	if (bClipMask)
	{
		DrawClassBars(PX, BY, PW, Seg);
	}
	BY += 10.0f * TextScale + 18.0f * TextScale + Gap;
	if (bMasks)
	{
		DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.62f), PX, BY, PW, 16.0f * TextScale);
		DrawLegendFit(PX + 6.0f, BY + 1.0f, PW - 12.0f, 1.0f, Seg);
	}
}

void AAUVHUD::DrawStatusLine(ULiveSegComponent* Seg, AAUVPawn* Pawn)
{
	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;

	const float Fps = Seg ? Seg->SegFps : 0.0f;
	const float Infer = Seg ? Seg->LastInferMs : 0.0f;
	const float E2E = Seg ? Seg->TextureAgeMs : 0.0f;
	const int32 W = Seg ? Seg->CaptureWidth : 0;
	const int32 H = Seg ? Seg->CaptureHeight : 0;
	const TCHAR* CamName = (Pawn && !Pawn->bPerceptionView) ? TEXT("CHASE") : TEXT("PERCEPTION");
	const int32 ModeNum = ModeNumber();

	const FString Status = (Seg && Seg->bSendOnly)
		? FString::Printf(TEXT("SEND-ONLY -> %s:%d | SENT FPS %.0f | %dx%d | cam: %s | mode %d"),
			*Seg->ServerHost, Seg->ServerPort, Seg->SentFps, W, H, CamName, ModeNum)
		: FString::Printf(TEXT("SEG FPS %.0f | INFER %.0f ms | %s %.0f ms | %dx%d | cam: %s | mode %d | %s | masks: %s"),
			Fps, Infer, (Seg && Seg->IsRealtimeDisplay()) ? TEXT("MASK AGE") : TEXT("E2E"),
			(Seg && Seg->IsRealtimeDisplay()) ? Seg->MaskAgeMs : E2E, W, H, CamName, ModeNum,
			*DetectModeText(Seg), Seg ? *Seg->SourceLabel() : TEXT("-"));

	float TW = 0.f, TH = 0.f;
	if (Canvas)
	{
		Canvas->TextSize(Font, Status, TW, TH, TextScale, TextScale);
	}

	// Build the two secondary lines first so the backing plate can cover all three and the
	// rows can be spaced by their MEASURED height (a fixed step overlaps once TextScale > 1).
	UFont* SmallFont = GEngine ? GEngine->GetSmallFont() : nullptr;

	FString Nav, Perf;
	float NavW = 0.f, NavH = 0.f, PerfW = 0.f, PerfH = 0.f;

	// board-driven survey: "BOARD NAV  SURVEY_PATCH  4/9  seq 7"
	const FString Board = Pawn ? Pawn->BoardNavStatusText() : FString();
	float BoardW = 0.f, BoardH = 0.f;
	if (!Board.IsEmpty() && Canvas)
	{
		Canvas->TextSize(SmallFont, Board, BoardW, BoardH, TextScale, TextScale);
	}

	if (Pawn)
	{
		Nav = FString::Printf(TEXT("%.0f cm/s   depth %.1f m   [WASD/QE or arrows+PgUp/PgDn move  mouse look  Shift fast  Ctrl slow  C/V cam  M hud  L light  P auto  K video  H map  N reset  B overlay]%s"),
			Pawn->GetSpeedCmS(), -Pawn->GetActorLocation().Z * 0.01f,
			Pawn->bAutopilot ? TEXT("  AUTOPILOT") : TEXT(""));
		if (Canvas)
		{
			Canvas->TextSize(SmallFont, Nav, NavW, NavH, TextScale, TextScale);
		}
	}
	if (bDrawPerfLine)
	{
		Perf = FString::Printf(TEXT("%.0f fps   game %.1f ms   render %.1f ms   gpu %.1f ms   %.0fx%.0f"),
			ShownFps, GameThreadMs, RenderThreadMs, GpuMs, CanvasSize.X, CanvasSize.Y);
		if (Canvas)
		{
			Canvas->TextSize(SmallFont, Perf, PerfW, PerfH, TextScale, TextScale);
		}
	}

	const float Pad = 6.0f * TextScale;
	const float PlateW = FMath::Max(FMath::Max3(TW, NavW, PerfW), BoardW) + 16.0f + 2.0f * Pad;
	const float PlateH = TH + NavH + PerfH + 3.0f * Pad + (Board.IsEmpty() ? 0.0f : BoardH + Pad * 0.5f);
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.55f), 8.0f, 8.0f, PlateW, PlateH);

	float LineY = 8.0f + Pad;
	DrawText(Status, (Seg && Seg->bOnline) ? CoralHudPalette::Text : CoralHudPalette::Warn,
		16.0f, LineY, Font, TextScale, false);
	LineY += TH + Pad * 0.5f;

	if (!Board.IsEmpty())
	{
		DrawText(Board, FLinearColor(1.0f, 0.85f, 0.35f, 1.0f), 16.0f, LineY, SmallFont, TextScale, false);
		LineY += BoardH + Pad * 0.5f;
	}

	if (!Nav.IsEmpty())
	{
		DrawText(Nav, FLinearColor(0.75f, 0.85f, 0.9f, 1.0f), 16.0f, LineY, SmallFont, TextScale, false);
		LineY += NavH + Pad * 0.5f;
	}

	if (!Perf.IsEmpty())
	{
		DrawText(Perf, FLinearColor(0.62f, 0.78f, 0.85f, 1.0f), 16.0f, LineY, SmallFont, TextScale, false);
	}
}

void AAUVHUD::DrawHUD()
{
	Super::DrawHUD();

	if (Canvas == nullptr)
	{
		return;
	}

	if (HudFont == nullptr && GEngine)
	{
		HudFont = GEngine->GetMediumFont();
		HudFontSmall = GEngine->GetSmallFont();
	}

	AAUVPawn* Pawn = nullptr;
	ULiveSegComponent* Seg = FindSegComponent(Pawn);

	const float SW = Canvas->SizeX;
	const float SH = Canvas->SizeY;
	const bool bOnline = (Seg != nullptr && Seg->bOnline);

	TextScale = (HudScaleOverride > 0.0f) ? HudScaleOverride
		: FMath::Clamp(SH / 900.0f, 1.0f, 2.5f);

	// ---- frame timings, published for the HUD line and for Python readout ----
	CanvasSize = FVector2D(SW, SH);
	if (UWorld* W = GetWorld())
	{
		const float Dt = W->GetDeltaSeconds();
		if (Dt > KINDA_SMALL_NUMBER)
		{
			const float Instant = 1.0f / Dt;
			ShownFps = (ShownFps <= 0.0f) ? Instant : FMath::Lerp(ShownFps, Instant, 0.1f);
		}
	}
	GameThreadMs = static_cast<float>(FPlatformTime::ToMilliseconds(GGameThreadTime));
	RenderThreadMs = static_cast<float>(FPlatformTime::ToMilliseconds(GRenderThreadTime));
	{
		// UE 5.8 no longer exposes GGPUFrameTime in a public header; the documented route
		// is to drain FRHIGPUFrameTimeHistory (GPUProfiler.h) and keep the newest timing.
		static FRHIGPUFrameTimeHistory::FState GpuTimeState;
		uint64 Cycles64 = 0;
		while (GpuTimeState.PopFrameCycles(Cycles64) != FRHIGPUFrameTimeHistory::EResult::Empty)
		{
			GpuMs = static_cast<float>(FPlatformTime::ToMilliseconds64(Cycles64));
		}
	}

	AccumulateAndLogPerf(Seg, Pawn);

	if (!bHudModeFromCmdLine)
	{
		bHudModeFromCmdLine = true;     // -hudmode=screens|0..5, once (scripted runs, screenshots)
		FString HM;
		if (FParse::Value(FCommandLine::Get(), TEXT("hudmode="), HM))
		{
			HM = HM.ToLower();
			if (HM == TEXT("screens") || HM == TEXT("0")) { Mode = EAUVHudMode::Screens; }
			else if (HM.IsNumeric() && FCString::Atoi(*HM) >= 1 && FCString::Atoi(*HM) <= 5)
			{
				Mode = static_cast<EAUVHudMode>(FCString::Atoi(*HM) - 1);
			}
			UE_LOG(LogCoralAUV, Log, TEXT("AUVHUD: -hudmode=%s -> mode %d"), *HM, ModeNumber());
		}
	}

	if (Seg)
	{
		Seg->bWantCameraTexture = false;           // DrawScreens turns it on while screen A shows
	}
	AAUVPlayerController* Flow = Cast<AAUVPlayerController>(PlayerOwner);
	bMenuRun = Flow && Flow->UsedMenus();
	if (Flow && !Flow->ShowDrivingHud())
	{
		// start screen / loading page: the Slate menu covers everything; behind Settings show
		// where the two screens will go
		if (Flow->IsSettingsOpen())
		{
			DrawScreens(Seg, true, PipMargin);
		}
		return;
	}

	const float BarH = 10.0f * TextScale;
	const float BarGap = 6.0f * TextScale;
	const float LabelH = 18.0f * TextScale;
	const float LegendH = 16.0f * TextScale;
	// Send-only: no mask, fractions or minimap come back, so their bars and plate are not drawn.
	const bool bSendOnly = (Seg != nullptr && Seg->bSendOnly);
	const bool bClassBars = bDrawClassBars && !bSendOnly;

	// A video checkpoint replaces the layout's screens: their 16:9 boxes would squeeze a 4:3 or
	// square clip, and the clip is the only thing being detected while it plays.
	const UCheckpointVideoComponent* Cp = Pawn ? Pawn->CheckpointVideo.Get() : nullptr;
	const bool bCheckpoint = Cp && Cp->IsHolding() && !bHealthMapView;

	float BottomLeftUsed = 0.0f;
	if (bCheckpoint)
	{
		const float StatusBottom = DrawCompactStatus(Seg, Pawn);
		DrawCheckpointView(Seg, Cp, StatusBottom + PipMargin);
	}
	else switch (bHealthMapView ? EAUVHudMode::Hidden : Mode)
	{
	case EAUVHudMode::Screens:
	{
		const float StatusBottom = DrawCompactStatus(Seg, Pawn);
		BottomLeftUsed = DrawScreens(Seg, Flow != nullptr && Flow->IsSettingsOpen(), StatusBottom + PipMargin);
		break;
	}

	case EAUVHudMode::MaskPip:
	case EAUVHudMode::OverlayPip:
	{
		// 25 % of screen area = half width x half height, bottom-right.
		const float PipW = SW * PipScale;
		const float PipH = SH * PipScale;
		const float PipX = SW - PipMargin - PipW;
		const float PipY = SH - PipMargin - (bDrawClassBars ? (BarH + BarGap + 16.0f * TextScale) : 0.0f) - PipH;

		const bool bOverlay = (Mode == EAUVHudMode::OverlayPip);
		DrawPanelMask(PipX, PipY, PipW, PipH, Seg, bOverlay);
		DrawBorder(PipX, PipY, PipW, PipH, bOnline ? CoralHudPalette::Border : CoralHudPalette::Warn);

		const FString Title = bSendOnly ? TEXT("SEND-ONLY: DETECTION RUNS ON THE BOARD")
			: (bOverlay ? TEXT("CORAL SEGMENTATION - OVERLAY") : TEXT("CORAL SEGMENTATION"));
		DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.55f), PipX, PipY - LabelH - LegendH - 4.0f, PipW, LabelH + LegendH + 4.0f);
		DrawLabel(Title, PipX + 6.0f, PipY - LabelH - LegendH - 2.0f, CoralHudPalette::Text, 1.0f);
		DrawLegendFit(PipX + 6.0f, PipY - LegendH - 1.0f, PipW - 12.0f, 1.0f, Seg);

		if (bClassBars)
		{
			DrawClassBars(PipX, PipY + PipH + BarGap, PipW, Seg);
		}
		break;
	}

	case EAUVHudMode::FullSeg:
	{
		DrawPanelMask(0.0f, 0.0f, SW, SH, Seg, false);

		const float SmallW = SW * 0.25f;
		const float SmallH = SmallW * 9.0f / 16.0f;
		DrawPanelRGB(PipMargin, PipMargin + 46.0f, SmallW, SmallH, Seg);
		DrawBorder(PipMargin, PipMargin + 46.0f, SmallW, SmallH, CoralHudPalette::Border);
		DrawLabel(TEXT("RGB"), PipMargin + 6.0f, PipMargin + 46.0f + SmallH + 4.0f, CoralHudPalette::Text, 1.0f);

		DrawLegendFit(PipMargin, SH - PipMargin - LegendH - BarH - BarGap - 16.0f, SW - 2.0f * PipMargin, 1.0f, Seg);
		if (bClassBars)
		{
			DrawClassBars(PipMargin, SH - PipMargin - BarH - 16.0f, SW - 2.0f * PipMargin, Seg);
		}
		break;
	}

	case EAUVHudMode::Split:
	{
		const float HalfW = SW * 0.5f;
		const float PanelH = FMath::Min(SH - 120.0f, HalfW * 9.0f / 16.0f);
		const float PanelY = (SH - PanelH) * 0.5f;

		DrawPanelRGB(0.0f, PanelY, HalfW, PanelH, Seg);
		DrawBorder(0.0f, PanelY, HalfW, PanelH, CoralHudPalette::Border);
		DrawLabel(TEXT("RGB"), 8.0f, PanelY + 4.0f, CoralHudPalette::Text, 1.0f);

		DrawPanelMask(HalfW, PanelY, HalfW, PanelH, Seg, false);
		DrawBorder(HalfW, PanelY, HalfW, PanelH, bOnline ? CoralHudPalette::Border : CoralHudPalette::Warn);
		DrawLabel(TEXT("CORAL SEGMENTATION"), HalfW + 8.0f, PanelY + 4.0f, CoralHudPalette::Text, 1.0f);

		DrawLegendFit(PipMargin, PanelY + PanelH + BarH + BarGap + 6.0f, SW - 2.0f * PipMargin, 1.0f, Seg);
		if (bClassBars)
		{
			DrawClassBars(PipMargin, PanelY + PanelH + BarGap, SW - 2.0f * PipMargin, Seg);
		}
		break;
	}

	case EAUVHudMode::Hidden:
	default:
		break;
	}

	// Bottom-LEFT health minimap, in every mode (the seg inset is bottom-right). Modes 3 and
	// 4 put a full-width class bar and a legend along the bottom, so lift the map above them.
	if (MinimapInsetVisible() && !bSendOnly && !bHealthMapView)
	{
		float BottomInset = 0.0f;
		if (bCheckpoint)
		{
			BottomInset = 0.0f;
		}
		else if (Mode == EAUVHudMode::FullSeg || Mode == EAUVHudMode::Split)
		{
			BottomInset = (bDrawClassBars ? (BarH + BarGap + 16.0f * TextScale) : 0.0f) + LegendH;
		}
		else if (Mode == EAUVHudMode::Screens)
		{
			BottomInset = BottomLeftUsed;          // stack above a screen in the bottom-left corner
		}
		DrawMinimap(Seg, BottomInset);
	}

	if (bHealthMapView)
	{
		DrawHealthMapView(Seg);
	}

	// Always-on status line (the screens layout draws its compact one).
	if (Mode != EAUVHudMode::Screens && !bCheckpoint)
	{
		DrawStatusLine(Seg, Pawn);
	}
	else if (bHealthMapView)
	{
		DrawCompactStatus(Seg, Pawn);
	}

	// Camera toast.
	if (FPlatformTime::Seconds() < CameraToastUntil && !CameraToastText.IsEmpty())
	{
		UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
		float TW = 0.f, TH = 0.f;
		Canvas->TextSize(Font, CameraToastText, TW, TH, 1.3f * TextScale, 1.3f * TextScale);
		const float X = (SW - TW) * 0.5f;
		const float Y = SH * 0.12f;
		DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.6f), X - 12.0f, Y - 6.0f, TW + 24.0f, TH + 12.0f);
		DrawText(CameraToastText, CoralHudPalette::Border, X, Y, Font, 1.3f * TextScale, false);
	}
}

void AAUVHUD::AccumulateAndLogPerf(ULiveSegComponent* Seg, AAUVPawn* Pawn)
{
	if (!bPerfIntervalFromCmdLine)
	{
		bPerfIntervalFromCmdLine = true;    // parse once
		FParse::Value(FCommandLine::Get(), TEXT("auvperf="), PerfLogIntervalSeconds);
	}
	if (PerfLogIntervalSeconds <= 0.0f)
	{
		return;
	}

	const double Now = FPlatformTime::Seconds();
	if (PerfWindowStart < 0.0)
	{
		PerfWindowStart = Now;
		PerfMasks0 = Seg ? Seg->MasksReceived : 0;
		PerfCaptures0 = Seg ? Seg->CapturesIssued : 0;
		return;
	}
	++PerfFrames;
	PerfGameMs += GameThreadMs;
	PerfRenderMs += RenderThreadMs;
	PerfGpuMs += GpuMs;

	const double Elapsed = Now - PerfWindowStart;
	if (Elapsed < PerfLogIntervalSeconds || PerfFrames == 0)
	{
		return;
	}

	// masks received / captures issued in this window, per second (not smoothed)
	const int32 Masks = Seg ? Seg->MasksReceived : 0;
	const int32 Captures = Seg ? Seg->CapturesIssued : 0;
	const double MaskRate = (Masks - PerfMasks0) / Elapsed;
	const double CaptureRate = (Captures - PerfCaptures0) / Elapsed;
	const FAUVMapMetrics* M = Seg ? &Seg->MapMetrics : nullptr;
	UE_LOG(LogCoralAUV, Log,
		TEXT("AUVPERF fps=%.1f game=%.1f render=%.1f gpu=%.1f | capture_hz=%.2f mask_hz=%.2f seg_fps=%.2f infer=%.1f srv_total=%.1f rtt=%.1f e2e=%.0f dropped=%d online=%d | ap=%d wp=%d/%d t=%.0f | map_frames=%d surveyed_m2=%.2f cov=%.4f bleached_m2=%.3f"),
		PerfFrames / Elapsed, PerfGameMs / PerfFrames, PerfRenderMs / PerfFrames, PerfGpuMs / PerfFrames,
		CaptureRate, MaskRate, Seg ? Seg->SegFps : 0.0f, Seg ? Seg->LastInferMs : 0.0f, Seg ? Seg->LastServerTotalMs : 0.0f,
		Seg ? Seg->LatencyMs : 0.0f, Seg ? Seg->TextureAgeMs : 0.0f, Seg ? Seg->DroppedFrames : 0,
		(Seg && Seg->bOnline) ? 1 : 0,
		(Pawn && Pawn->bAutopilot) ? 1 : 0, Pawn ? Pawn->AutopilotIndex + 1 : 0, Pawn ? Pawn->AutopilotWaypoints.Num() : 0,
		Pawn ? Pawn->AutopilotElapsed : 0.0f,
		(M && M->bValid) ? M->Frames : 0, (M && M->bValid) ? M->SurveyedAreaM2 : 0.0f,
		(M && M->bValid) ? M->CoverageFraction : 0.0f, (M && M->bValid) ? M->BleachedAreaM2 : 0.0f);

	// Send-only: nothing comes back, so the line above reads zeros for masks; this one says
	// what actually went out.
	const int32 Sent = Seg ? Seg->FramesSent : 0;
	if (Seg && Seg->bSendOnly)
	{
		UE_LOG(LogCoralAUV, Log, TEXT("AUVPERF_SEND sent_hz=%.2f frames_sent=%d connected=%d host=%s:%d"),
			(Sent - PerfSent0) / Elapsed, Sent, Seg->bOnline ? 1 : 0, *Seg->ServerHost, Seg->ServerPort);
	}
	else if (Seg)
	{
		// The detection display: requests out, masks in, and how old the masks are (capture world
		// time -> arrival; age_shown = the mean age of the mask on screen over the window).
		float LagMean = 0.f, LagMin = 0.f, LagMax = 0.f, AgeShown = 0.f;
		int32 LagN = 0;
		Seg->TakeDetectWindow(LagMean, LagMin, LagMax, LagN, AgeShown);
		const FString Link = Seg->StreamStateText();
		UE_LOG(LogCoralAUV, Log,
			TEXT("AUVPERF_DETECT mode=%s link=%s src=\"%s\" sent_hz=%.2f mask_hz=%.2f lag_ms=%.0f lag_min=%.0f lag_max=%.0f age_shown_ms=%.0f rtt=%.1f srv_rx=%d srv_done=%d srv_skipped=%d comp=%d mask_classes=%d/%d mask_colours=%d"),
			FReefWatchSettings::DetectModeKey(Seg->GetDetectMode()), Link.IsEmpty() ? TEXT("synced") : *Link.Replace(TEXT(" "), TEXT("_")),
			*Seg->SourceLabel(), (Sent - PerfSent0) / Elapsed, MaskRate, LagMean, LagMin, LagMax, AgeShown,
			Seg->LatencyMs, Seg->SrvFramesRx, Seg->SrvFramesDone, Seg->SrvFramesSkipped, Seg->HasCompensatedMask() ? 1 : 0,
			// shown / asked for, and the distinct colours actually in the newest mask
			Seg->GetShownMaskClasses(), Seg->GetRequestedMaskClasses(), Seg->CountMaskColours());
	}

	PerfWindowStart = Now;
	PerfFrames = 0;
	PerfGameMs = PerfRenderMs = PerfGpuMs = 0.0;
	PerfMasks0 = Masks;
	PerfCaptures0 = Captures;
	PerfSent0 = Sent;
}
