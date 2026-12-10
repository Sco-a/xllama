// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: image dialog and diffusion. Split out of MainPage.cpp (#549); shared
// includes and helpers are in mainpage-internal.h.

#include "mainpage-internal.h"

#ifdef XLLAMA_UWP

namespace xllama {

// ---------------------------------------------------------------------------
// ShowImageDialog — currently reports unavailable (no diffusion backend
// in this fork); kept as the entry point for a future backend.
// Plain ORT DirectML coexists with the XAML compositor (887A0036 applies only
// to ORT GenAI chat DML, not this pipeline — see docs/uwp-constraints.md §7).
// ---------------------------------------------------------------------------

winrt::fire_and_forget MainPageController::ShowImageDialog() {
    auto self = shared_from_this();
    if (m_is_running.load())
        co_return;

    winrt::Windows::UI::Xaml::Controls::StackPanel panel;
    panel.Orientation(Orientation::Vertical);
    panel.Spacing(12);

    // Last generated image (if any) — loaded from LocalState via a stream so a
    // regenerated file is never masked by URI caching.
    winrt::Windows::UI::Xaml::Controls::TextBlock imgStatus;
    imgStatus.TextWrapping(TextWrapping::Wrap);
    panel.Children().Append(imgStatus);
    try {
        auto local = ApplicationData::Current().LocalFolder();
        auto file = co_await local.GetFileAsync(L"diffuse-out.png");
        auto stream = co_await file.OpenAsync(winrt::Windows::Storage::FileAccessMode::Read);
        winrt::Windows::UI::Xaml::Media::Imaging::BitmapImage bmp;
        co_await bmp.SetSourceAsync(stream);
        winrt::Windows::UI::Xaml::Controls::Image img;
        img.Source(bmp);
        img.MaxHeight(320);
        imgStatus.Text(L"Last generated image (512×512):");
        panel.Children().Append(img);
    } catch (...) {
        imgStatus.Text(L"No image generated yet.");
    }

    winrt::Windows::UI::Xaml::Controls::TextBlock lastSeed;
    lastSeed.Opacity(0.7);
    const std::string previous_seed = ::xllama::read_local_text("diffuse-seed.txt");
    lastSeed.Text(previous_seed.empty()
                      ? L"Last seed: none"
                      : L"Last seed: " + ::xllama::utf8_to_wstring(previous_seed));
    panel.Children().Append(lastSeed);

    winrt::Windows::UI::Xaml::Controls::TextBox promptBox;
    no_keyboard_on_programmatic_focus(promptBox);
    promptBox.Header(winrt::box_value(L"Image prompt"));
    // Show the prompt that produced the image above it, not a fixed suggestion.
    // The dialog already displays the last image and its seed, so a hardcoded
    // string here made the three disagree: the Store listing screenshot showed a
    // pixel-art robot with "a red sports car on a mountain road at sunset"
    // underneath, and pressing Generate would have produced neither.
    {
        const std::string last = ::xllama::read_local_text("prompt.txt");
        promptBox.Text(last.empty() ? L"a red sports car on a mountain road at sunset"
                                    : ::xllama::utf8_to_wstring(last).c_str());
    }
    promptBox.TextWrapping(TextWrapping::Wrap);
    promptBox.AcceptsReturn(false);
    promptBox.FontSize(16);
    panel.Children().Append(promptBox);

    winrt::Windows::UI::Xaml::Controls::Slider stepsSlider;
    stepsSlider.Minimum(::xllama::diffusion::kStepsMin);
    stepsSlider.Maximum(::xllama::diffusion::kStepsInteractiveMax);
    stepsSlider.StepFrequency(1);
    stepsSlider.Value(::xllama::diffusion::kDefaultSteps);
    stepsSlider.Header(winrt::box_value(L"Steps"));
    panel.Children().Append(stepsSlider);

    winrt::Windows::UI::Xaml::Controls::TextBox seedBox;
    no_keyboard_on_programmatic_focus(seedBox);
    seedBox.Header(winrt::box_value(L"Seed (0 = random)"));
    seedBox.Text(std::to_wstring(self->m_diffuse_seed));
    seedBox.InputScope([] {
        winrt::Windows::UI::Xaml::Input::InputScopeName name;
        name.NameValue(winrt::Windows::UI::Xaml::Input::InputScopeNameValue::Number);
        winrt::Windows::UI::Xaml::Input::InputScope scope;
        scope.Names().Append(name);
        return scope;
    }());
    panel.Children().Append(seedBox);

    winrt::Windows::UI::Xaml::Controls::TextBlock note;
    note.TextWrapping(TextWrapping::Wrap);
    note.Opacity(0.7);
    note.Text(L"Image generation is not available in this build.");
    panel.Children().Append(note);

    // The Image dialog currently always generates with sd-turbo-fp16. The
    // helper still keys off licence-then-id so a future non-Stability image
    // model can hide the line without a second UI change. See
    // stability_attribution.h for the mapping.
    constexpr const wchar_t* kDiffusionModel = L"sd-turbo-fp16";
    if (::xllama::show_stability_attribution(
            ::xllama::wstring_to_utf8(std::wstring(kDiffusionModel)))) {
        winrt::Windows::UI::Xaml::Controls::TextBlock credit;
        credit.TextWrapping(TextWrapping::Wrap);
        credit.Opacity(0.7);
        credit.Text(::xllama::utf8_to_wstring(std::string(::xllama::kStabilityAttribution)));
        panel.Children().Append(credit);
    }

    winrt::Windows::UI::Xaml::Controls::ScrollViewer sv;
    sv.Content(panel);
    sv.MaxHeight(480);
    sv.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);

    winrt::Windows::UI::Xaml::Controls::ContentDialog dlg;
    dlg.Title(winrt::box_value(L"Image generation"));
    dlg.Content(sv);
    dlg.PrimaryButtonText(L"Generate");
    dlg.CloseButtonText(L"Close");
    dlg.XamlRoot(m_root.XamlRoot());
    ApTrackDialog(dlg);

    auto result = co_await dlg.ShowAsync();
    if (result != winrt::Windows::UI::Xaml::Controls::ContentDialogResult::Primary)
        co_return;

    // Image generation is not part of this fork (no diffusion model in the
    // catalogue, no ORT backend): fail before reading controls, persisting
    // settings, downloading anything, or releasing the resident chat model.
    self->SetStatus(L"Image generation is not available in this build.", StatusKind::Error);
    co_return;
}
} // namespace xllama

#endif // XLLAMA_UWP
