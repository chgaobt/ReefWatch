// ReefWatchSim.

#include "ReefWatchMenu.h"
#include "ReefWatchSettings.h"
#include "ReefWatchWater.h"

#include "Brushes/SlateColorBrush.h"
#include "Brushes/SlateRoundedBoxBrush.h"
#include "Input/Events.h"
#include "InputCoreTypes.h"
#include "Styling/CoreStyle.h"
#include "Styling/SlateTypes.h"
#include "Widgets/Images/SThrobber.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/Layout/SSpacer.h"
#include "Widgets/Layout/SWidgetSwitcher.h"
#include "Widgets/Notifications/SProgressBar.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/SOverlay.h"
#include "Widgets/Text/STextBlock.h"

#define LOCTEXT_NAMESPACE "ReefWatchMenu"

namespace RWStyle
{
	// The HUD's colours (AUVHUD.cpp CoralHudPalette), so menus and HUD read as one thing.
	static const FLinearColor Accent(0.10f, 0.85f, 0.75f, 1.0f);
	static const FLinearColor Text(0.90f, 0.97f, 1.0f, 1.0f);
	static const FLinearColor Dim(0.62f, 0.75f, 0.82f, 1.0f);
	static const FLinearColor Panel(0.015f, 0.045f, 0.065f, 0.94f);
	static const FLinearColor DeepTop(0.004f, 0.020f, 0.040f, 1.0f);
	static const FLinearColor DeepBottom(0.010f, 0.110f, 0.140f, 1.0f);

	const FSlateBrush* White()
	{
		static const FSlateColorBrush Brush(FLinearColor::White);
		return &Brush;
	}

	const FSlateBrush* PanelBrush()
	{
		static const FSlateRoundedBoxBrush Brush(FLinearColor::White, 10.0f, FLinearColor(0.10f, 0.85f, 0.75f, 0.35f), 1.0f);
		return &Brush;
	}

	const FButtonStyle& Button()
	{
		static FButtonStyle Style = []()
		{
			FButtonStyle S = FCoreStyle::Get().GetWidgetStyle<FButtonStyle>("Button");
			S.SetNormal(FSlateRoundedBoxBrush(FLinearColor(0.025f, 0.13f, 0.16f, 0.92f), 6.0f, FLinearColor(0.10f, 0.85f, 0.75f, 0.45f), 1.0f));
			S.SetHovered(FSlateRoundedBoxBrush(FLinearColor(0.05f, 0.28f, 0.31f, 0.96f), 6.0f, FLinearColor(0.10f, 0.95f, 0.85f, 1.0f), 1.5f));
			S.SetPressed(FSlateRoundedBoxBrush(FLinearColor(0.015f, 0.08f, 0.10f, 1.0f), 6.0f, FLinearColor(0.10f, 0.95f, 0.85f, 1.0f), 1.5f));
			S.SetDisabled(FSlateRoundedBoxBrush(FLinearColor(0.06f, 0.07f, 0.08f, 0.7f), 6.0f, FLinearColor(0.3f, 0.3f, 0.3f, 0.4f), 1.0f));
			S.SetNormalPadding(FMargin(0.0f));
			S.SetPressedPadding(FMargin(0.0f));
			return S;
		}();
		return Style;
	}

	FSlateFontInfo Font(const char* Face, int32 Size)
	{
		return FCoreStyle::GetDefaultFontStyle(Face, Size);
	}

	/** Vertical gradient from bands (Slate has no gradient brush in the core style). */
	TSharedRef<SWidget> Gradient(const FLinearColor& Top, const FLinearColor& Bottom, float Alpha, int32 Bands = 48)
	{
		TSharedRef<SVerticalBox> Box = SNew(SVerticalBox);
		for (int32 i = 0; i < Bands; ++i)
		{
			FLinearColor C = FMath::Lerp(Top, Bottom, static_cast<float>(i) / (Bands - 1));
			C.A = Alpha;
			Box->AddSlot().FillHeight(1.0f)
			[
				SNew(SBorder).BorderImage(White()).BorderBackgroundColor(C).Padding(0.0f)
			];
		}
		return Box;
	}

	TSharedRef<SWidget> Label(const FText& T, int32 Size, const FLinearColor& Color, const char* Face = "Regular")
	{
		return SNew(STextBlock).Text(T).Font(Font(Face, Size)).ColorAndOpacity(Color);
	}

	TSharedRef<SWidget> Title()
	{
		return SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().AutoWidth()
			[
				SNew(STextBlock).Text(LOCTEXT("TitleReef", "Reef")).Font(Font("Bold", 92)).ColorAndOpacity(Text)
			]
			+ SHorizontalBox::Slot().AutoWidth()
			[
				SNew(STextBlock).Text(LOCTEXT("TitleWatch", "Watch")).Font(Font("Bold", 92)).ColorAndOpacity(Accent)
			];
	}
}

// =========================================================================================
void SRWMenu::Construct(const FArguments& InArgs, const FRWMenuCallbacks& InCallbacks)
{
	CB = InCallbacks;
	ChildSlot
	[
		SNew(SWidgetSwitcher)
		.WidgetIndex_Lambda([this]() { return static_cast<int32>(Page); })
		+ SWidgetSwitcher::Slot()[BuildStart()]
		+ SWidgetSwitcher::Slot()[BuildLoading()]
		+ SWidgetSwitcher::Slot()[BuildPause()]
		+ SWidgetSwitcher::Slot()[BuildSettings()]
	];
}

FReply SRWMenu::OnKeyDown(const FGeometry& MyGeometry, const FKeyEvent& InKeyEvent)
{
	if (InKeyEvent.GetKey() == EKeys::Escape)
	{
		CB.Escape();
		return FReply::Handled();
	}
	return SCompoundWidget::OnKeyDown(MyGeometry, InKeyEvent);
}

TSharedRef<SWidget> SRWMenu::MakeButton(const FText& Label, const FText& Sub, TFunction<void()> OnClick,
	float Width, TFunction<bool()> Enabled)
{
	TSharedRef<SVerticalBox> Content = SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight()
		[
			SNew(STextBlock).Text(Label).Font(RWStyle::Font("Bold", Sub.IsEmpty() ? 18 : 22)).ColorAndOpacity(RWStyle::Text)
		];
	if (!Sub.IsEmpty())
	{
		Content->AddSlot().AutoHeight().Padding(0.0f, 2.0f, 0.0f, 0.0f)
		[
			SNew(STextBlock).Text(Sub).Font(RWStyle::Font("Regular", 12)).ColorAndOpacity(RWStyle::Dim)
		];
	}
	return SNew(SBox).WidthOverride(Width).Padding(FMargin(0.0f, 5.0f))
	[
		SNew(SButton)
		.ButtonStyle(&RWStyle::Button())
		.ContentPadding(FMargin(18.0f, 10.0f))
		.IsEnabled_Lambda([Enabled]() { return Enabled ? Enabled() : true; })
		.OnClicked_Lambda([OnClick]() { OnClick(); return FReply::Handled(); })
		[
			Content
		]
	];
}

// ---------------------------------------------------------------------------- start
TSharedRef<SWidget> SRWMenu::BuildStart()
{
	return SNew(SOverlay)
		+ SOverlay::Slot()
		[
			RWStyle::Gradient(RWStyle::DeepTop, RWStyle::DeepBottom, 1.0f)
		]
		+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Center).Padding(FMargin(120.0f, 40.0f))
		[
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight()[RWStyle::Title()]
			+ SVerticalBox::Slot().AutoHeight().Padding(4.0f, 0.0f, 0.0f, 4.0f)
			[
				RWStyle::Label(LOCTEXT("Sub1", "AUV coral-reef survey simulator"), 24, RWStyle::Text)
			]
			+ SVerticalBox::Slot().AutoHeight().Padding(4.0f, 0.0f, 0.0f, 36.0f)
			[
				RWStyle::Label(LOCTEXT("Sub2", "Tabuhan P1, Bali  ·  Gaussian-splat reef scan  ·  live coral-health detection"), 15, RWStyle::Dim)
			]
			+ SVerticalBox::Slot().AutoHeight()
			[
				MakeButton(LOCTEXT("Start", "Start"), LOCTEXT("StartSub", "Free drive: pilot the AUV over the reef yourself"),
					[this]() { CB.Start(false); }, 460.0f)
			]
			+ SVerticalBox::Slot().AutoHeight()
			[
				MakeButton(LOCTEXT("Survey", "Auto Survey"), LOCTEXT("SurveySub", "Lawnmower autopilot over the 15 x 15 m plot (about 8 min, P takes over)"),
					[this]() { CB.Start(true); }, 460.0f)
			]
			+ SVerticalBox::Slot().AutoHeight()
			[
				MakeButton(LOCTEXT("Settings", "Settings"), LOCTEXT("SettingsSub", "HUD screens, detection display, health map, water look"),
					[this]() { CB.OpenSettings(); }, 460.0f)
			]
			+ SVerticalBox::Slot().AutoHeight()
			[
				MakeButton(LOCTEXT("Quit", "Quit"), FText::GetEmpty(), [this]() { CB.Quit(); }, 460.0f)
			]
			+ SVerticalBox::Slot().AutoHeight().Padding(4.0f, 28.0f, 0.0f, 0.0f)
			[
				SNew(STextBlock).Font(RWStyle::Font("Regular", 13)).ColorAndOpacity(RWStyle::Dim)
				.Text_Lambda([this]() { return CB.StatusLine(); })
			]
		]
		+ SOverlay::Slot().HAlign(HAlign_Right).VAlign(VAlign_Bottom).Padding(FMargin(40.0f, 28.0f))
		[
			RWStyle::Label(LOCTEXT("Footer", "ReefWatch capstone  ·  detection: R34-DAPPM on the PC GPU  ·  every session is recorded for a board replay"), 12, RWStyle::Dim)
		];
}

// ---------------------------------------------------------------------------- loading
static TSharedRef<SWidget> LoadingBody(TSharedRef<SWidget> ProgressRow, TSharedRef<SWidget> DetailRow)
{
	return SNew(SOverlay)
		+ SOverlay::Slot()
		[
			RWStyle::Gradient(RWStyle::DeepTop, RWStyle::DeepBottom, 1.0f)
		]
		+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
		[
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)[RWStyle::Title()]
			+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center).Padding(0.0f, 10.0f, 0.0f, 4.0f)
			[
				RWStyle::Label(LOCTEXT("LoadingTitle", "Loading the reef"), 34, RWStyle::Text, "Bold")
			]
			+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center).Padding(0.0f, 0.0f, 0.0f, 26.0f)
			[
				RWStyle::Label(LOCTEXT("LoadingSub", "Tabuhan P1  ·  9 Gaussian-splat tiles, about 28 million splats"), 16, RWStyle::Dim)
			]
			+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)[ProgressRow]
			+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center).Padding(0.0f, 12.0f, 0.0f, 0.0f)[DetailRow]
			+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center).Padding(0.0f, 44.0f, 0.0f, 0.0f)
			[
				RWStyle::Label(LOCTEXT("LoadingKeys", "W/A/S/D move   Q/E depth   mouse look   Shift fast   P autopilot   Tab health map   Esc menu"), 14, RWStyle::Dim)
			]
		];
}

TSharedRef<SWidget> SRWMenu::BuildLoading()
{
	return LoadingBody(
		SNew(SBox).WidthOverride(620.0f).HeightOverride(12.0f)
		[
			SNew(SProgressBar)
			.FillColorAndOpacity(RWStyle::Accent)
			.Percent_Lambda([this]() { return CB.LoadingProgress(); })
		],
		SNew(STextBlock).Font(RWStyle::Font("Regular", 15)).ColorAndOpacity(RWStyle::Text)
		.Text_Lambda([this]() { return CB.LoadingDetail(); }));
}

// ---------------------------------------------------------------------------- pause
TSharedRef<SWidget> SRWMenu::BuildPause()
{
	struct FRow { const TCHAR* Key; const TCHAR* Action; };
	static const FRow Rows[] = {
		{ TEXT("W / S / A / D, arrows"), TEXT("move") },
		{ TEXT("Q / E, PgDn / PgUp"), TEXT("depth") },
		{ TEXT("mouse, Left / Right"), TEXT("turn and pitch") },
		{ TEXT("Shift / Ctrl"), TEXT("fast / slow") },
		{ TEXT("P"), TEXT("survey autopilot on / off") },
		{ TEXT("K"), TEXT("video checkpoint now (K again ends it)") },
		{ TEXT("C or V"), TEXT("perception / chase camera") },
		{ TEXT("M"), TEXT("HUD layout: screens, PIP, overlay, full mask, split, status") },
		{ TEXT("Tab"), TEXT("full health map") },
		{ TEXT("H"), TEXT("small health-map inset") },
		{ TEXT("N"), TEXT("reset the health map") },
		{ TEXT("B"), TEXT("health overlay on the reef") },
		{ TEXT("L"), TEXT("headlight") },
		{ TEXT("Esc"), TEXT("this menu") },
	};
	TSharedRef<SVerticalBox> Controls = SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 0.0f, 0.0f, 10.0f)
		[
			RWStyle::Label(LOCTEXT("Controls", "Controls"), 22, RWStyle::Text, "Bold")
		];
	for (const FRow& R : Rows)
	{
		Controls->AddSlot().AutoHeight().Padding(0.0f, 3.0f)
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().AutoWidth()
			[
				SNew(SBox).WidthOverride(210.0f)
				[
					RWStyle::Label(FText::FromString(R.Key), 14, RWStyle::Accent, "Bold")
				]
			]
			+ SHorizontalBox::Slot().AutoWidth()
			[
				RWStyle::Label(FText::FromString(R.Action), 14, RWStyle::Text)
			]
		];
	}

	return SNew(SOverlay)
		+ SOverlay::Slot()
		[
			SNew(SBorder).BorderImage(RWStyle::White()).BorderBackgroundColor(FLinearColor(0.0f, 0.0f, 0.0f, 0.55f))
		]
		+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
		[
			SNew(SBorder).BorderImage(RWStyle::PanelBrush()).BorderBackgroundColor(RWStyle::Panel).Padding(FMargin(36.0f, 30.0f))
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Top)
				[
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 0.0f, 0.0f, 14.0f)
					[
						RWStyle::Label(LOCTEXT("Paused", "Paused"), 40, RWStyle::Text, "Bold")
					]
					+ SVerticalBox::Slot().AutoHeight()[MakeButton(LOCTEXT("Resume", "Resume"), FText::GetEmpty(), [this]() { CB.Resume(); }, 300.0f)]
					+ SVerticalBox::Slot().AutoHeight()[MakeButton(LOCTEXT("PSettings", "Settings"), FText::GetEmpty(), [this]() { CB.OpenSettings(); }, 300.0f)]
					+ SVerticalBox::Slot().AutoHeight()[MakeButton(LOCTEXT("PMap", "Health map  (Tab)"), FText::GetEmpty(), [this]() { CB.HealthMap(); }, 300.0f)]
					+ SVerticalBox::Slot().AutoHeight()[MakeButton(LOCTEXT("PMain", "Main menu"), FText::GetEmpty(), [this]() { CB.MainMenu(); }, 300.0f)]
					+ SVerticalBox::Slot().AutoHeight()[MakeButton(LOCTEXT("PQuit", "Quit"), FText::GetEmpty(), [this]() { CB.Quit(); }, 300.0f)]
				]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Top).Padding(48.0f, 8.0f, 0.0f, 0.0f)
				[
					Controls
				]
			]
		];
}

// ---------------------------------------------------------------------------- settings
TSharedRef<SWidget> SRWMenu::BuildScreenSection(const FText& Title, FRWScreenSettings* S)
{
	auto CornerButton = [this, S](ERWCorner C, const FText& Name)
	{
		return SNew(SBox).Padding(FMargin(0.0f, 0.0f, 6.0f, 0.0f))
		[
			SNew(SButton)
			.ButtonStyle(&RWStyle::Button())
			.ContentPadding(FMargin(10.0f, 5.0f))
			.OnClicked_Lambda([this, S, C]() { S->Corner = C; CB.SettingsChanged(); return FReply::Handled(); })
			[
				SNew(STextBlock).Text(Name).Font(RWStyle::Font("Bold", 12))
				.ColorAndOpacity_Lambda([S, C]() { return FSlateColor(S->Corner == C ? RWStyle::Accent : RWStyle::Dim); })
			]
		];
	};
	auto Row = [](const FText& Name, TSharedRef<SWidget> Body)
	{
		return SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
			[
				SNew(SBox).WidthOverride(92.0f)[RWStyle::Label(Name, 14, RWStyle::Text)]
			]
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)[Body];
	};
	auto Slider = [this](float Min, float Max, TFunction<float()> Get, TFunction<void(float)> Set)
	{
		return SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)
			[
				SNew(SSlider).MinValue(Min).MaxValue(Max).StepSize(0.01f)
				.SliderBarColor(FLinearColor(0.2f, 0.3f, 0.35f, 1.0f)).SliderHandleColor(RWStyle::Accent)
				.Value_Lambda([Get]() { return Get(); })
				.OnValueChanged_Lambda([this, Set](float V) { Set(V); CB.SettingsChanged(); })
			]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(12.0f, 0.0f, 0.0f, 0.0f)
			[
				SNew(SBox).WidthOverride(56.0f)
				[
					SNew(STextBlock).Font(RWStyle::Font("Regular", 14)).ColorAndOpacity(RWStyle::Text)
					.Text_Lambda([Get]() { return FText::FromString(FString::Printf(TEXT("%.0f %%"), Get() * 100.0f)); })
				]
			];
	};

	return SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 14.0f, 0.0f, 6.0f)
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)
			[
				RWStyle::Label(Title, 18, RWStyle::Accent, "Bold")
			]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
			[
				SNew(SCheckBox)
				.IsChecked_Lambda([S]() { return S->bEnabled ? ECheckBoxState::Checked : ECheckBoxState::Unchecked; })
				.OnCheckStateChanged_Lambda([this, S](ECheckBoxState St) { S->bEnabled = (St == ECheckBoxState::Checked); CB.SettingsChanged(); })
				[
					RWStyle::Label(LOCTEXT("Show", "show"), 14, RWStyle::Text)
				]
			]
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f)
		[
			Row(LOCTEXT("Corner", "Corner"),
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().AutoWidth()[CornerButton(ERWCorner::TopLeft, LOCTEXT("TL", "top left"))]
				+ SHorizontalBox::Slot().AutoWidth()[CornerButton(ERWCorner::TopRight, LOCTEXT("TR", "top right"))]
				+ SHorizontalBox::Slot().AutoWidth()[CornerButton(ERWCorner::BottomLeft, LOCTEXT("BL", "bottom left"))]
				+ SHorizontalBox::Slot().AutoWidth()[CornerButton(ERWCorner::BottomRight, LOCTEXT("BR", "bottom right"))])
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f)
		[
			Row(LOCTEXT("Size", "Size"), Slider(FRWScreenSettings::MinSize, FRWScreenSettings::MaxSize,
				[S]() { return S->Size; }, [S](float V) { S->Size = V; }))
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f)
		[
			Row(LOCTEXT("Opacity", "Opacity"), Slider(FRWScreenSettings::MinOpacity, 1.0f,
				[S]() { return S->Opacity; }, [S](float V) { S->Opacity = V; }))
		];
}

TSharedRef<SWidget> SRWMenu::BuildWaterSection()
{
	TSharedRef<SHorizontalBox> Buttons = SNew(SHorizontalBox);
	for (const FString& Key : FReefWatchWater::MenuKeys())
	{
		const FRWWaterPreset* P = FReefWatchWater::Find(Key);
		if (P == nullptr)
		{
			continue;
		}
		const FText Name = FText::FromString(P->Label);
		Buttons->AddSlot().AutoWidth().Padding(FMargin(0.0f, 0.0f, 6.0f, 0.0f))
		[
			SNew(SButton)
			.ButtonStyle(&RWStyle::Button())
			.ContentPadding(FMargin(10.0f, 5.0f))
			.OnClicked_Lambda([this, Key]() { CB.WaterChanged(Key); return FReply::Handled(); })
			[
				SNew(STextBlock).Text(Name).Font(RWStyle::Font("Bold", 12))
				.ColorAndOpacity_Lambda([this, Key]() { return FSlateColor(CB.ActiveWater().Equals(Key) ? RWStyle::Accent : RWStyle::Dim); })
			]
		];
	}
	return SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 16.0f, 0.0f, 6.0f)
		[
			RWStyle::Label(LOCTEXT("WaterTitle", "Water"), 18, RWStyle::Accent, "Bold")
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 2.0f)[Buttons]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f, 0.0f, 0.0f)
		[
			SNew(STextBlock).Font(RWStyle::Font("Regular", 12)).ColorAndOpacity(RWStyle::Dim).AutoWrapText(true)
			.Text_Lambda([this]()
			{
				const FRWWaterPreset* P = FReefWatchWater::Find(CB.ActiveWater());
				const FString D = P ? P->Detail : FString(TEXT("(no water preset applied yet)"));
				return FText::FromString(D + TEXT("  Same look for your view and the model camera."));
			})
		];
}

TSharedRef<SWidget> SRWMenu::BuildDetectSection()
{
	FReefWatchSettings* Set = &FReefWatchSettings::Get();
	TSharedRef<SHorizontalBox> Buttons = SNew(SHorizontalBox);
	const ERWDetectMode Modes[3] = { ERWDetectMode::Synced, ERWDetectMode::Realtime, ERWDetectMode::RealtimeMC };
	for (const ERWDetectMode M : Modes)
	{
		Buttons->AddSlot().AutoWidth().Padding(FMargin(0.0f, 0.0f, 6.0f, 0.0f))
		[
			SNew(SButton)
			.ButtonStyle(&RWStyle::Button())
			.ContentPadding(FMargin(10.0f, 5.0f))
			.OnClicked_Lambda([this, M]() { CB.DetectModeChanged(M); return FReply::Handled(); })
			[
				SNew(STextBlock).Text(FText::FromString(FReefWatchSettings::DetectModeLabel(M))).Font(RWStyle::Font("Bold", 12))
				.ColorAndOpacity_Lambda([this, M]() { return FSlateColor(CB.ActiveDetectMode() == M ? RWStyle::Accent : RWStyle::Dim); })
			]
		];
	}
	// "Mask classes" row: 4 health | 7 classes (WANT_NATIVE_CLASSES, from the next request)
	TSharedRef<SHorizontalBox> MaskButtons = SNew(SHorizontalBox)
		+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(0.0f, 0.0f, 12.0f, 0.0f))
		[
			RWStyle::Label(LOCTEXT("MaskClasses", "Mask classes"), 14, RWStyle::Text)
		];
	const int32 MaskCounts[2] = { 4, 7 };
	for (const int32 N : MaskCounts)
	{
		MaskButtons->AddSlot().AutoWidth().Padding(FMargin(0.0f, 0.0f, 6.0f, 0.0f))
		[
			SNew(SButton)
			.ButtonStyle(&RWStyle::Button())
			.ContentPadding(FMargin(10.0f, 5.0f))
			.OnClicked_Lambda([this, N]() { CB.MaskClassesChanged(N); return FReply::Handled(); })
			[
				SNew(STextBlock).Text(FText::FromString(FReefWatchSettings::MaskClassesLabel(N))).Font(RWStyle::Font("Bold", 12))
				.ColorAndOpacity_Lambda([this, N]() { return FSlateColor(CB.ActiveMaskClasses() == N ? RWStyle::Accent : RWStyle::Dim); })
			]
		];
	}
	return SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 16.0f, 0.0f, 6.0f)
		[
			RWStyle::Label(LOCTEXT("DetectTitle", "Detection display"), 18, RWStyle::Accent, "Bold")
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 2.0f)[Buttons]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f, 0.0f, 0.0f)
		[
			SNew(STextBlock).Font(RWStyle::Font("Regular", 12)).ColorAndOpacity(RWStyle::Dim).AutoWrapText(true)
			.Text_Lambda([this]()
			{
				switch (CB.ActiveDetectMode())
				{
				case ERWDetectMode::Realtime:
					return LOCTEXT("DetectRt", "Streams at camera rate and never waits; the detector answers the newest frames it can. Screen A is the live camera with the newest mask on top and its age - the mask trails the motion.");
				case ERWDetectMode::RealtimeMC:
					return LOCTEXT("DetectMc", "As Real time, but the old mask is reprojected to the current camera pose (reef plane at the measured height), so it stays on the coral while the AUV moves.");
				default:
					return LOCTEXT("DetectSync", "One frame at a time: the detector sets the pace (about 8 fps on the KV260). Screen A shows the exact frame the mask came from.");
				}
			})
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f, 0.0f, 0.0f)
		[
			SNew(SCheckBox)
			.IsChecked_Lambda([Set]() { return Set->bMaskOverlayOnCamera ? ECheckBoxState::Checked : ECheckBoxState::Unchecked; })
			.OnCheckStateChanged_Lambda([this, Set](ECheckBoxState St) { Set->bMaskOverlayOnCamera = (St == ECheckBoxState::Checked); CB.SettingsChanged(); })
			[
				RWStyle::Label(LOCTEXT("OverlaySync", "Synced: also draw the mask over screen A"), 14, RWStyle::Text)
			]
		]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 8.0f, 0.0f, 0.0f)[MaskButtons]
		+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f, 0.0f, 0.0f)
		[
			SNew(STextBlock).Font(RWStyle::Font("Regular", 12)).ColorAndOpacity(RWStyle::Dim).AutoWrapText(true)
			.Text_Lambda([this]()
			{
				return CB.ActiveMaskClasses() == 7
					? LOCTEXT("Mask7", "Screen B shows the model's own 7 classes (bleached, dead, alive, rock, ocean, sand, other) with the server's colours. The health map stays 4 classes.")
					: LOCTEXT("Mask4", "Screen B shows the 4 health classes the map uses (live, bleached, degraded, other).");
			})
		];
}

TSharedRef<SWidget> SRWMenu::BuildSettings()
{
	FReefWatchSettings* Set = &FReefWatchSettings::Get();     // process-wide, outlives the widget
	return SNew(SOverlay)
		+ SOverlay::Slot()
		[
			SNew(SBorder).BorderImage(RWStyle::White()).BorderBackgroundColor(FLinearColor(0.0f, 0.0f, 0.0f, 0.25f))
		]
		+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
		[
			SNew(SBox).WidthOverride(640.0f)
			[
				SNew(SBorder).BorderImage(RWStyle::PanelBrush()).BorderBackgroundColor(RWStyle::Panel).Padding(FMargin(32.0f, 24.0f))
				[
					// scrolls when the window is too short for the whole page (e.g. 1280x720)
					SNew(SScrollBox)
					+ SScrollBox::Slot()
					[
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight()
					[
						RWStyle::Label(LOCTEXT("SettingsTitle", "Settings"), 34, RWStyle::Text, "Bold")
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 2.0f, 0.0f, 4.0f)
					[
						RWStyle::Label(LOCTEXT("SettingsHint", "Changes show on the HUD behind this panel and are kept for next time."), 13, RWStyle::Dim)
					]
					+ SVerticalBox::Slot().AutoHeight()[BuildScreenSection(LOCTEXT("ScreenA", "Screen A  ·  camera view"), &Set->Camera)]
					+ SVerticalBox::Slot().AutoHeight()[BuildScreenSection(LOCTEXT("ScreenB", "Screen B  ·  model mask"), &Set->Mask)]
					+ SVerticalBox::Slot().AutoHeight()[BuildDetectSection()]
					+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 16.0f, 0.0f, 6.0f)
					[
						RWStyle::Label(LOCTEXT("MapTitle", "Health map"), 18, RWStyle::Accent, "Bold")
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 2.0f)
					[
						SNew(SCheckBox)
						.IsChecked_Lambda([Set]() { return Set->bMinimapInset ? ECheckBoxState::Checked : ECheckBoxState::Unchecked; })
						.OnCheckStateChanged_Lambda([this, Set](ECheckBoxState St) { Set->bMinimapInset = (St == ECheckBoxState::Checked); CB.SettingsChanged(); })
						[
							RWStyle::Label(LOCTEXT("Inset", "Small health-map inset, bottom left (H)"), 14, RWStyle::Text)
						]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 4.0f, 0.0f, 0.0f)
					[
						MakeButton(LOCTEXT("FullMap", "View the full health map  (Tab)"), FText::GetEmpty(), [this]() { CB.HealthMap(); },
							360.0f, [this]() { return CB.InGame(); })
					]
					+ SVerticalBox::Slot().AutoHeight()[BuildWaterSection()]
					+ SVerticalBox::Slot().AutoHeight().Padding(0.0f, 18.0f, 0.0f, 0.0f)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().AutoWidth()
						[
							MakeButton(LOCTEXT("Defaults", "Reset to defaults"), FText::GetEmpty(), [this]() { CB.ResetSettings(); }, 220.0f)
						]
						+ SHorizontalBox::Slot().FillWidth(1.0f)[SNew(SSpacer)]
						+ SHorizontalBox::Slot().AutoWidth()
						[
							MakeButton(LOCTEXT("Back", "Back"), FText::GetEmpty(), [this]() { CB.Back(); }, 160.0f)
						]
					]
					]
				]
			]
		];
}

// =========================================================================================
void SRWLoadingSplash::Construct(const FArguments& InArgs)
{
	ChildSlot
	[
		LoadingBody(
			SNew(SCircularThrobber).Radius(18.0f),
			RWStyle::Label(LOCTEXT("SplashDetail", "reading the splat tiles"), 15, RWStyle::Text))
	];
}

#undef LOCTEXT_NAMESPACE
