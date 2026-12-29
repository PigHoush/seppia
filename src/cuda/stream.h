#pragma once

#include "cuda/check.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <utility>

namespace seppia::cuda {

class OwnedStream {
  public:
    OwnedStream() noexcept = default;
    ~OwnedStream() noexcept { reset(); }

    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;

    OwnedStream(OwnedStream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}
    OwnedStream& operator=(OwnedStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    static OwnedStream create(bool high_priority = false) {
        OwnedStream out;
        if (high_priority) {
            int least = 0;
            int greatest = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            CUDA_CHECK(cudaStreamCreateWithPriority(&out.stream_, cudaStreamNonBlocking, greatest));
        } else {
            CUDA_CHECK(cudaStreamCreateWithFlags(&out.stream_, cudaStreamNonBlocking));
        }
        return out;
    }

    Stream get() const noexcept { return stream_; }
    explicit operator bool() const noexcept { return stream_ != nullptr; }

    void reset() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

  private:
    Stream stream_ = nullptr;
};

class Event {
  public:
    Event() noexcept = default;
    ~Event() noexcept { reset(); }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    Event(Event&& other) noexcept : event_(std::exchange(other.event_, nullptr)) {}
    Event& operator=(Event&& other) noexcept {
        if (this != &other) {
            reset();
            event_ = std::exchange(other.event_, nullptr);
        }
        return *this;
    }

    static Event create(unsigned int flags = cudaEventDisableTiming) {
        Event out;
        CUDA_CHECK(cudaEventCreateWithFlags(&out.event_, flags));
        return out;
    }

    void record(Stream stream) {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::record: empty event");
        CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void record_external(Stream stream) {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::record_external: empty event");
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        const unsigned int flags = (status == cudaStreamCaptureStatusActive)
                                       ? cudaEventRecordExternal
                                       : cudaEventRecordDefault;
        CUDA_CHECK(cudaEventRecordWithFlags(event_, stream, flags));
    }

    bool is_ready() const {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::is_ready: empty event");
        const cudaError_t err = cudaEventQuery(event_);
        if (err == cudaSuccess) return true;
        if (err == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return false;
        }
        CUDA_CHECK(err);
        return false;
    }

    void wait(Stream stream) const {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::wait: empty event");
        CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0));
    }

    void sync() const {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::sync: empty event");
        CUDA_CHECK(cudaEventSynchronize(event_));
    }

    void sync_noexcept() const noexcept {
        if (event_ != nullptr && !is_fatal_error(cudaPeekAtLastError())) {
            (void)cudaEventSynchronize(event_);
        }
    }

    cudaEvent_t get() const noexcept { return event_; }
    explicit operator bool() const noexcept { return event_ != nullptr; }

    void reset() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

  private:
    cudaEvent_t event_ = nullptr;
};

inline void sync_download(const Event& ev) { ev.sync(); }
inline void sync_stage(const Event& ev) { ev.sync(); }
inline void sync_setup(const Event& ev) { ev.sync(); }
inline void sync_diagnostic(const Event& ev) { ev.sync(); }  // dead-wiring-ok: test-hook
inline void drain_teardown(const Event& ev) noexcept { ev.sync_noexcept(); }

class [[nodiscard]] CaptureModeScope {
  public:
    explicit CaptureModeScope(cudaStreamCaptureMode mode) noexcept {
        cudaStreamCaptureMode cur = mode;
        if (cudaThreadExchangeStreamCaptureMode(&cur) == cudaSuccess) {
            prev_ = cur;
            active_ = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    ~CaptureModeScope() noexcept {
        if (active_) {
            cudaStreamCaptureMode cur = prev_;
            if (cudaThreadExchangeStreamCaptureMode(&cur) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    CaptureModeScope(const CaptureModeScope&) = delete;
    CaptureModeScope& operator=(const CaptureModeScope&) = delete;

  private:
    cudaStreamCaptureMode prev_ = cudaStreamCaptureModeGlobal;
    bool active_ = false;
};

class [[nodiscard]] ActivityFence {
  public:
    ActivityFence(Event& ev, bool& armed, Stream stream) noexcept
        : ev_(&ev), armed_(&armed), stream_(stream) {}
    ~ActivityFence() noexcept {
        if (ev_ != nullptr && *ev_) {
            try {
                ev_->record_external(stream_);
                *armed_ = true;
            } catch (...) {
                drain_teardown(stream_);
            }
        }
    }
    ActivityFence(const ActivityFence&) = delete;
    ActivityFence& operator=(const ActivityFence&) = delete;

  private:
    Event* ev_ = nullptr;
    bool* armed_ = nullptr;
    Stream stream_ = nullptr;
};

class [[nodiscard]] StreamFork {
  public:
    StreamFork() noexcept = default;
    StreamFork(Stream main_stream, Stream side_stream, Event& start_ev, Event& done_ev)
        : main_(main_stream), side_(side_stream), done_(&done_ev), active_(true) {
        if (main_stream == nullptr || side_stream == nullptr || main_stream == side_stream ||
            !start_ev || !done_ev) {
            active_ = false;
            throw std::invalid_argument(
                "cuda::StreamFork requires distinct non-null streams and initialized events");
        }
        start_ev.record(main_);
        start_ev.wait(side_);
    }

    ~StreamFork() noexcept { join_noexcept(); }

    StreamFork(const StreamFork&) = delete;
    StreamFork& operator=(const StreamFork&) = delete;

    StreamFork(StreamFork&& other) noexcept
        : main_(std::exchange(other.main_, nullptr)),
          side_(std::exchange(other.side_, nullptr)),
          done_(std::exchange(other.done_, nullptr)),
          active_(std::exchange(other.active_, false)),
          done_recorded_(std::exchange(other.done_recorded_, false)) {}

    StreamFork& operator=(StreamFork&& other) noexcept {
        if (this != &other) {
            join_noexcept();
            main_ = std::exchange(other.main_, nullptr);
            side_ = std::exchange(other.side_, nullptr);
            done_ = std::exchange(other.done_, nullptr);
            active_ = std::exchange(other.active_, false);
            done_recorded_ = std::exchange(other.done_recorded_, false);
        }
        return *this;
    }

    Stream stream() const noexcept { return side_; }
    bool is_active() const noexcept { return active_; }

    void mark_done() {
        if (!active_ || done_recorded_) return;
        done_->record(side_);
        done_recorded_ = true;
    }

    void release_join() noexcept {
        active_ = false;
        done_recorded_ = false;
    }

    void join() {
        if (!active_) return;
        active_ = false;
        if (!done_recorded_) {
            done_->record(side_);
            done_recorded_ = true;
        }
        done_->wait(main_);
    }

  private:
    void join_noexcept() noexcept {
        if (!active_) return;
        active_ = false;
        if (done_ != nullptr && *done_ && side_ != nullptr && main_ != nullptr) {
            cudaError_t err = cudaSuccess;
            if (!done_recorded_) {
                err = cudaEventRecord(done_->get(), side_);
                done_recorded_ = (err == cudaSuccess);
            }
            if (err == cudaSuccess) {
                err = cudaStreamWaitEvent(main_, done_->get(), 0);
            }
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    Stream main_ = nullptr;
    Stream side_ = nullptr;
    Event* done_ = nullptr;
    bool active_ = false;
    bool done_recorded_ = false;
};

}  // namespace seppia::cuda
