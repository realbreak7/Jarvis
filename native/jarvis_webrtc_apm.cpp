// Thin C ABI around the system WebRTC audio processing module.
#include "modules/audio_processing/include/audio_processing.h"

#include <array>
#include <new>

extern "C" {

struct JarvisApm {
    webrtc::AudioProcessing* apm;
    int sample_rate;
    int frame;
};

JarvisApm* jarvis_apm_create(int sample_rate) {
    if (sample_rate != 16000 && sample_rate != 32000 && sample_rate != 48000) {
        return nullptr;
    }
    webrtc::AudioProcessing* apm = webrtc::AudioProcessingBuilder().Create();
    if (apm == nullptr) {
        return nullptr;
    }
    webrtc::AudioProcessing::Config config;
    // Speex cancels Jarvis playback. This instance only decides whether the
    // cleaned microphone frame contains speech. Linear AEC export crashes in
    // the installed WebRTC 1.3 library, so it stays off.
    config.echo_canceller.enabled = false;
    config.echo_canceller.mobile_mode = false;
    config.echo_canceller.export_linear_aec_output = false;
    config.high_pass_filter.enabled = true;
    config.noise_suppression.enabled = true;
    config.noise_suppression.level = webrtc::AudioProcessing::Config::NoiseSuppression::kLow;
    config.voice_detection.enabled = true;
    apm->ApplyConfig(config);
    if (apm->Initialize() != 0) {
        delete apm;
        return nullptr;
    }
    JarvisApm* handle = new (std::nothrow) JarvisApm();
    if (handle == nullptr) {
        delete apm;
        return nullptr;
    }
    handle->apm = apm;
    handle->sample_rate = sample_rate;
    handle->frame = sample_rate / 100;
    return handle;
}

void jarvis_apm_destroy(JarvisApm* handle) {
    if (handle == nullptr) {
        return;
    }
    delete handle->apm;
    delete handle;
}

int jarvis_apm_render(JarvisApm* handle, const float* samples, int count) {
    if (handle == nullptr || samples == nullptr || count != handle->frame) {
        return -1;
    }
    const float* src[1] = {samples};
    float* dst[1] = {const_cast<float*>(samples)};
    webrtc::StreamConfig config(handle->sample_rate, 1);
    return handle->apm->ProcessReverseStream(src, config, config, dst);
}

int jarvis_apm_capture(
    JarvisApm* handle,
    float* samples,
    int count,
    int delay_ms,
    int* has_voice,
    float* linear
) {
    if (handle == nullptr || samples == nullptr || count != handle->frame) {
        return -1;
    }
    float* channels[1] = {samples};
    webrtc::StreamConfig config(handle->sample_rate, 1);
    handle->apm->set_stream_delay_ms(delay_ms < 0 ? 0 : delay_ms);
    int status = handle->apm->ProcessStream(channels, config, config, channels);
    if (has_voice != nullptr) {
        webrtc::AudioProcessingStats stats = handle->apm->GetStatistics();
        *has_voice = (stats.voice_detected && *stats.voice_detected) ? 1 : 0;
    }
    if (linear != nullptr) {
        std::array<float, 160> block{};
        rtc::ArrayView<std::array<float, 160>> view(&block, 1);
        if (handle->apm->GetLinearAecOutput(view)) {
            for (int i = 0; i < 160; ++i) {
                linear[i] = block[static_cast<size_t>(i)];
            }
        } else {
            for (int i = 0; i < count && i < 160; ++i) {
                linear[i] = samples[i];
            }
        }
    }
    return status;
}

}
