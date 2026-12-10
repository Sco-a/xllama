// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: image dialog and diffusion. Split out of MainPage.cpp (#549); shared
// includes and helpers are in mainpage-internal.h.

#include "mainpage-internal.h"

#ifdef XLLAMA_UWP

namespace xllama {

// ---------------------------------------------------------------------------
// ShowImageDialog — view the last generated image and run SD-Turbo in-process.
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
    stepsSlider.Header(winrt::box_value(L"Steps (SD-Turbo: 1 is enough)"));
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

    winrt::Windows::UI::Xaml::Controls::ToggleSwitch taesdToggle;
    taesdToggle.Header(winrt::box_value(L"TAESD fast VAE (smaller decoder, ~4.5 s total)"));
    taesdToggle.IsOn(self->m_diffuse_taesd);
    panel.Children().Append(taesdToggle);

    winrt::Windows::UI::Xaml::Controls::TextBlock note;
    note.TextWrapping(TextWrapping::Wrap);
    note.Opacity(0.7);
    note.Text(L"Generate runs SD-Turbo on the GPU in-process. Progress appears in the "
              L"status bar; press Cancel to abort between UNet steps.");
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

    const std::string seed_text = ::xllama::wstring_to_utf8(std::wstring(seedBox.Text().c_str()));
    // Empty = 0 = random. Otherwise a whole number in uint32, the seed domain of
    // the pipeline (diffusion/request.h); "12abc" is rejected, not read as 12.
    const std::optional<long long> requested_seed =
        seed_text.empty() ? std::optional<long long>(0) : ::xllama::parse_knob_i64(seed_text);
    if (!requested_seed) {
        self->SetStatus(L"Invalid image seed", StatusKind::Error);
        co_return;
    }
    if (*requested_seed < 0 || *requested_seed > std::numeric_limits<uint32_t>::max()) {
        self->SetStatus(L"Image seed must fit uint32", StatusKind::Error);
        co_return;
    }
    self->m_diffuse_seed = static_cast<uint32_t>(*requested_seed);
    self->m_diffuse_taesd = taesdToggle.IsOn();
    self->SaveSettings();

    // Image generation is not part of this fork (no diffusion model in the
    // catalogue, no ORT backend): fail before downloading anything or
    // releasing the resident chat model. The flow below is unreachable
    // until a diffusion backend returns.
    self->SetStatus(L"Image generation is not available in this build.", StatusKind::Error);
    co_return;
}

// ---------------------------------------------------------------------------
// StartDiffusion — run SD-Turbo on a background MTA thread (same as the
// diffuse-inproc.flag experiment in App.cpp, but driven from the Image dialog).
// ---------------------------------------------------------------------------

void MainPageController::StartDiffusion(::xllama::ComputeJobAdmission::Handle permit) {
    if (!permit)
        return;
    if (m_is_running.load() || m_train_running.load() || m_diffuse_running.load()) {
        SetStatus(L"Busy — wait for the current job to finish", StatusKind::Error);
        return;
    }

    m_diffuse_running.store(true);
    SetRunning(true);
    m_loadingBar.IsIndeterminate(true);
    SetStatus(L"Generating image (seed " + std::to_wstring(m_last_diffuse_seed) + L")...",
              StatusKind::Working);

    // Reset stale state from a previous run: a leftover cancel flag would abort
    // the new run at the first UNet-step check, and a leftover "done"/"error"
    // progress line would flash in the status bar before the worker's first write.
    _wremove(local_wpath(L"diffuse-cancel.flag").c_str());
    ::xllama::write_local_text("diffuse-progress.txt", "start");

    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();

    if (!m_diffuse_timer) {
        m_diffuse_timer = winrt::Windows::UI::Xaml::DispatcherTimer{};
        m_diffuse_timer.Interval(std::chrono::milliseconds(200));
    } else {
        m_diffuse_timer.Stop();
        m_diffuse_timer.Tick(m_diffuse_tick_token);
    }
    auto weak_self = std::weak_ptr<MainPageController>(self);
    m_diffuse_tick_token =
        m_diffuse_timer.Tick([weak_self](IInspectable const&, IInspectable const&) {
            if (auto s = weak_self.lock())
                s->PollDiffuseProgress();
        });
    m_diffuse_timer.Start();

    std::thread([self, dispatcher, permit = std::move(permit)]() {
        bool published = false;
        try {
            winrt::init_apartment(); // MTA — ApplicationData + ORT DML
            // Free the resident chat model first when the pipeline would not fit
            // next to it (#548); the permit is held, so the hub lock comes second.
            if (::xllama::diffusion::make_room_for_diffusion(::xllama::session_hub(),
                                                             ::xllama::working_set_mb(),
                                                             ::xllama::app_memory_limit_mb()))
                ::xllama::log_output("[xllama] diffuse: released the resident chat model to fit "
                                     "the image pipeline\n");
            published = ::xllama::bridge::run_diffuse() != 0;
        } catch (const std::exception& ex) {
            ::xllama::log_output(std::string("[xllama] diffuse thread: ") + ex.what() + "\n");
        } catch (...) {
            ::xllama::log_output("[xllama] diffuse thread: unknown exception\n");
        }
        dispatcher.RunAsync(CoreDispatcherPriority::Normal,
                            [self, permit, published]() { self->FinishDiffusion(published); });
    }).detach();
}

void MainPageController::PollDiffuseProgress() {
    const std::string stage = ::xllama::read_local_text("diffuse-progress.txt");
    if (stage.empty())
        return;
    SetStatus(format_diffuse_stage(stage),
              stage == "error" ? StatusKind::Error
                               : (stage == "done" ? StatusKind::Success : StatusKind::Working));
}

void MainPageController::FinishDiffusion(bool published) {
    if (m_diffuse_timer) {
        m_diffuse_timer.Stop();
        m_diffuse_timer.Tick(m_diffuse_tick_token);
    }
    m_diffuse_running.store(false);

    const std::string stage = ::xllama::read_local_text("diffuse-progress.txt");
    if (published) {
        SetStatus(L"Image ready — open [*] Image to view", StatusKind::Success);
    } else if (stage == "cancelled") {
        SetStatus(L"Image generation cancelled", StatusKind::Info);
    } else {
        SetStatus(L"Image generation failed — see xllama.log", StatusKind::Error);
    }
    SetRunning(false);
}

} // namespace xllama

#endif // XLLAMA_UWP
