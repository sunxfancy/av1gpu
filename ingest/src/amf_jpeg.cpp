#include "amf_jpeg.h"
#ifdef _WIN32
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>
#else
#include <dlfcn.h>
#endif
#include <cstring>
#include <thread>
#include <chrono>
#include <core/Factory.h>
#include <components/VideoDecoderUVD.h>


struct AmfJpeg::State {
#ifdef _WIN32
    HMODULE dll = nullptr;
    Microsoft::WRL::ComPtr<ID3D11Device> device;
#else
    void *dll = nullptr;
#endif
    amf::AMFContextPtr ctx;
    amf::AMFComponentPtr decoder;
    int width = 0, height = 0;
    ~State() {
        if (decoder) { decoder->Terminate(); decoder.Release(); }
        if (ctx) { ctx->Terminate(); ctx.Release(); }
#ifdef _WIN32
        if (dll) FreeLibrary(dll);
#else
        if (dll) dlclose(dll);
#endif
    }
};

AmfJpeg::AmfJpeg() = default;
AmfJpeg::~AmfJpeg() = default;

bool AmfJpeg::open(const char luid[8]) {
    auto s = std::make_unique<State>();
#ifdef _WIN32
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory1> dxgi;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&dxgi)))) return false;
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; SUCCEEDED(dxgi->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf())); ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x1002 &&
            std::memcmp(&desc.AdapterLuid, luid, sizeof(desc.AdapterLuid)) == 0) break;
        adapter.Reset();
    }
    if (!adapter || FAILED(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
        D3D11_CREATE_DEVICE_VIDEO_SUPPORT, nullptr, 0, D3D11_SDK_VERSION, &s->device, nullptr, nullptr))) return false;
    s->dll = LoadLibraryExW(AMF_DLL_NAME, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!s->dll) return false;
    auto init = reinterpret_cast<AMFInit_Fn>(GetProcAddress(s->dll, AMF_INIT_FUNCTION_NAME));
#else
    (void)luid;
    s->dll = dlopen(AMF_DLL_NAMEA, RTLD_NOW | RTLD_LOCAL);
    if (!s->dll) return false;
    auto init = reinterpret_cast<AMFInit_Fn>(dlsym(s->dll, AMF_INIT_FUNCTION_NAME));
#endif
    amf::AMFFactory *factory = nullptr;
    if (!init || init(AMF_FULL_VERSION, &factory) != AMF_OK ||
        factory->CreateContext(&s->ctx) != AMF_OK) return false;
#ifdef _WIN32
    if (s->ctx->InitDX11(s->device.Get()) != AMF_OK) return false;
#else
    amf::AMFContext1Ptr vk(s->ctx);
    if (!vk || vk->InitVulkan(nullptr) != AMF_OK) return false;
#endif
    if (factory->CreateComponent(s->ctx, AMFVideoDecoderUVD_MJPEG, &s->decoder) != AMF_OK) return false;
    amf::AMFCapsPtr caps;
    if (s->decoder->GetCaps(&caps) != AMF_OK || caps->GetAccelerationType() != amf::AMF_ACCEL_HARDWARE) return false;
    state = std::move(s);
    return true;
}

bool AmfJpeg::decode(const uint8_t *jpeg, size_t size, int width, int height, std::vector<uint8_t> (&planes)[3]) {
    State &s = *state;
    if (s.width != width || s.height != height) {
        if (s.width) s.decoder->Terminate();
        s.width = s.height = 0;
        s.decoder->SetProperty(AMF_VIDEO_DECODER_LOW_LATENCY, true);
        if (s.decoder->Init(amf::AMF_SURFACE_NV12, width, height) != AMF_OK) return false;
        s.width = width; s.height = height;
    }
    amf::AMFBufferPtr input;
    if (s.ctx->AllocBuffer(amf::AMF_MEMORY_HOST, size, &input) != AMF_OK) return false;
    std::memcpy(input->GetNative(), jpeg, size);
    if (s.decoder->SubmitInput(input) != AMF_OK) { s.decoder->Flush(); return false; }
    amf::AMFDataPtr data;
    AMF_RESULT result;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        result = s.decoder->QueryOutput(&data);
        if (data || (result != AMF_REPEAT && result != AMF_OK)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    if (result != AMF_OK || !data) { s.decoder->Flush(); return false; }
    amf::AMFSurfacePtr surface(data);
    if (!surface || surface->GetFormat() != amf::AMF_SURFACE_NV12 ||
        surface->Convert(amf::AMF_MEMORY_HOST) != AMF_OK) return false;
    for (int c = 0; c < 3; ++c) {
        auto *plane = surface->GetPlaneAt(c ? 1 : 0);
        const int w = c ? (width + 1) / 2 : width, h = c ? (height + 1) / 2 : height;
        const int stride = c ? 2 : 1;
        if (!plane || !plane->GetNative() || plane->GetOffsetX() || plane->GetOffsetY() ||
            plane->GetWidth() < w || plane->GetHeight() < h || plane->GetHPitch() < w * stride) return false;
        const int pitch = (w + 7) & ~7, rows = (h + 7) & ~7;
        planes[c].resize(size_t(pitch) * rows);
        for (int y = 0; y < h; ++y) {
            auto *dst = planes[c].data() + size_t(y) * pitch;
            auto *src = static_cast<const uint8_t *>(plane->GetNative()) + size_t(y) * plane->GetHPitch();
            if (!c) std::memcpy(dst, src, w);
            else for (int x = 0; x < w; ++x) dst[x] = src[2*x+c-1];
            std::memset(dst + w, dst[w-1], pitch - w);
        }
        for (int y = h; y < rows; ++y)
            std::memcpy(planes[c].data() + size_t(y) * pitch, planes[c].data() + size_t(h-1) * pitch, pitch);
    }
    return true;
}
