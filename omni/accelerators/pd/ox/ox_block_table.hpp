// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <cassert>
#include <cerrno>
#include <system_error>
#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <cstdio>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <boost/asio/buffer.hpp>

#include "ox_config.hpp"

namespace asio = boost::asio;
using asio::co_spawn;
using asio::detached;
using asio::experimental::concurrent_channel;
using asio::ip::tcp;

using request_id_t = std::string;
using client_id_t = std::string;
using block_id_t = int64_t;
using block_list_t = std::vector<block_id_t>;
using table_id_t = int64_t;

class BlockTable : public std::enable_shared_from_this<BlockTable>
{
public:
    explicit BlockTable(Config &config)
        : num_blocks(config.num_blocks),
          config(config)
    {
        const std::string &path = config.block_table_shm;

        // check block_table_shm: shm path or bin file path
        const bool path_ok = path_exists(path);
        if (!path_ok) {
            open_from_file_or_fallback_shm(path);
        } else if (is_directory(path)) {
            // if block_table_shm is a folder path --> go shm_open
            std::string shm_name = "/" + basename_of(path);
            open_posix_shm(shm_name);
        } else if (is_regular_file(path)) {
            // if block_table_shm is a file path --> go file open
            open_from_file_or_fallback_shm(path);
        } else {
            throw std::system_error(EINVAL, std::generic_category(), "block_table_shm is neither a directory nor a regular file");
        }

        // maybe_pin_as_leader();

    }

    ~BlockTable()
    {
        if (base && base != MAP_FAILED) {
            if (did_pin_) {
                ::munlock(base, map_size);
            }
            ::munmap(base, map_size);
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    inline int max_blocks() const noexcept { return num_blocks; }

    inline void *block_addr(table_id_t table_id, size_t block_id)
    {
        assert(block_id < static_cast<size_t>(num_blocks));
        char *ptr = static_cast<char *>(base)
                  + table_id * static_cast<ptrdiff_t>(config.block_table_size())
                  + block_id * static_cast<ptrdiff_t>(config.block_size);

        assert(ptr >= static_cast<char *>(base));
        assert(ptr + config.block_size <= static_cast<char *>(base) + map_size);
        return ptr;
    }

    inline size_t block_tp_size()
    {
        return config.block_size / config.tp_size();
    }
    

    inline void *block_tp_addr(table_id_t table_id, size_t block_id, int rank)
    {
        return static_cast<char *>(block_addr(table_id, block_id)) + block_tp_size() * rank;
    }

    std::vector<boost::asio::mutable_buffer> get_buffers(table_id_t table_id, block_list_t &block_ids, int rank)
    {
        std::vector<boost::asio::mutable_buffer> buffers;
        buffers.reserve(block_ids.size());

        for (auto id : block_ids)
        {
            buffers.emplace_back(block_tp_addr(table_id, static_cast<size_t>(id), rank), block_tp_size());
        }
        return buffers;
    }

    std::vector<boost::asio::mutable_buffer> get_buffers_interleaved(table_id_t table_id, block_list_t &block_ids, int rank)
    {
        std::vector<boost::asio::mutable_buffer> buffers;
        buffers.reserve(block_ids.size() * 61 * 128);

        size_t token_stride = 704 * 2;
        size_t rank_stride = token_stride / config.tp_size();

        //std::cout << "TP:" << config.tp_size() << " size:" << (61 * 128 * rank_stride) << std::endl;
        for (auto id : block_ids)
        {
            char * ptr = static_cast<char *>(block_addr(table_id, id)) + rank * rank_stride;
            for(int layer = 0; layer < 61; layer++)
            {
                for(int token = 0; token < 128; token++)
                {
                    buffers.emplace_back(ptr, rank_stride);
                    ptr += token_stride;
                }
            }
            
        }
        return buffers;
    }

    // inline size_t block_L_count(size_t D_dim) const {
    //     assert(D_dim > 0);
    //     assert(config.block_size % D_dim == 0);
    //     return config.block_size / D_dim;
    // }

    // inline size_t block_rank_slice_size(size_t D_dim) const {
    //     assert(config.tp_size() > 0);
    //     assert(D_dim % static_cast<size_t>(config.tp_size()) == 0);
    //     return D_dim / static_cast<size_t>(config.tp_size());
    // }

    // std::vector<boost::asio::mutable_buffer>
    // get_buffers(table_id_t table_id, block_list_t& block_ids, int rank, size_t D_dim)
    // {
    //     std::vector<boost::asio::mutable_buffer> buffers;
        
    //     const size_t L = block_L_count(D_dim);
    //     const size_t slice_sz = block_rank_slice_size(D_dim);
        
    //     buffers.reserve(block_ids.size() * L);

    //     for (auto id : block_ids) {
    //         char* block_start = static_cast<char*>(block_addr(table_id, static_cast<size_t>(id)));
            
    //         for (size_t l = 0; l < L; ++l) {
    //             char* chunk_start = block_start + l * D_dim;
    //             char* rank_chunk_start = chunk_start + rank * slice_sz;
                
    //             assert(rank_chunk_start >= static_cast<char*>(base));
    //             assert(rank_chunk_start + slice_sz <= static_cast<char*>(base) + map_size);
                
    //             buffers.emplace_back(rank_chunk_start, slice_sz);
    //         }
    //     }
    //     return buffers;
    // }

private:
//     static bool try_mlock_onfault(void* addr, size_t len) {
// // #if defined(__linux__) && defined(MLOCK_ONFAULT)
//         return (::mlock2(addr, len, MLOCK_ONFAULT) == 0);
// // #else
// //         (void)addr; (void)len; return false;
// // #endif
//     }

    static void mlock_in_chunks(void* addr, size_t len, size_t chunk = (64ULL<<20)) {
        auto* p = static_cast<unsigned char*>(addr);
        for (size_t off = 0; off < len; off += chunk) {
            size_t now = std::min(chunk, len - off);
            if (::mlock(p + off, now) != 0) {
            }
        }
    }

    bool try_become_mlock_leader_by_fd(int fd_) {
        struct flock fl{};
        fl.l_type   = F_WRLCK;     
        fl.l_whence = SEEK_SET;
        fl.l_start  = 0;
        fl.l_len    = 1;          
        return (::fcntl(fd_, F_SETLK, &fl) == 0);
    }

    void maybe_pin_as_leader() {
        if (fd < 0) return;
    
        constexpr int kRetries = 50;
        constexpr int kSleepMs = 20;
        for (int i = 0; i < kRetries; ++i) {
            if (try_become_mlock_leader_by_fd(fd)) {
                is_leader_ = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(kSleepMs));
        }
    
        if (!is_leader_) {
            return;
        }
    
        // if (try_mlock_onfault(base, map_size)) {
        //     did_pin_ = true;
        //     return;
        // }
    
        mlock_in_chunks(base, map_size, 64ULL<<20);
        did_pin_ = true;
    }


private:
    static bool path_exists(const std::string &p)
    {
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0;
    }

    static bool is_directory(const std::string &p)
    {
        struct stat st{};
        if (::stat(p.c_str(), &st) != 0) return false;
        return S_ISDIR(st.st_mode);
    }

    static bool is_regular_file(const std::string &p)
    {
        struct stat st{};
        if (::stat(p.c_str(), &st) != 0) return false;
        return S_ISREG(st.st_mode);
    }

    static std::string basename_of(const std::string &path)
    {
        if (path.empty()) return {};
        auto pos = path.find_last_of('/');
        if (pos == std::string::npos) return path;
        if (pos + 1 >= path.size()) return {};
        return path.substr(pos + 1);
    }

    void open_from_file_or_fallback_shm(const std::string &filepath)
    {
        std::string base = basename_of(filepath);
        if (base.empty()) {
            throw std::system_error(EINVAL, std::generic_category(), "invalid path for deriving shm name");
        }
        std::string shm_name = "/" + base;

        open_file_backed(filepath);
    }

    void open_posix_shm(const std::string &name)
    {
        fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0)
        {
            map_size = config.shm_mem_size();
            if (::ftruncate(fd, static_cast<off_t>(map_size)) != 0)
            {
                int e = errno; ::close(fd); fd = -1;
                throw std::system_error(e, std::generic_category(), "ftruncate(shm) failed");
            }
        }
        else
        {
            if (errno == EEXIST)
            {
                fd = ::shm_open(name.c_str(), O_RDWR, 0);
                if (fd < 0) {
                    throw std::system_error(errno, std::generic_category(), "shm_open open failed");
                }
                map_size = config.shm_mem_size();
            }
            else
            {
                throw std::system_error(errno, std::generic_category(), "shm_open create failed");
            }
        }
        map_fd_shared();
    }

    void open_file_backed(const std::string &filepath)
    {
        const size_t desired = config.shm_mem_size();

        int flags = O_RDWR | O_CREAT;
        fd = ::open(filepath.c_str(), flags, 0600);
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open file failed");
        }

        struct stat st{};
        size_t current = 0;
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            current = static_cast<size_t>(st.st_size);
        }

        if (current < desired) {
            if (::ftruncate(fd, static_cast<off_t>(desired)) != 0) {
                int e = errno; ::close(fd); fd = -1;
                throw std::system_error(e, std::generic_category(), "ftruncate(file) failed");
            }
        }
        map_size = desired;
        map_fd_shared();
    }

    void map_fd_shared()
    {
        base = ::mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            int e = errno; ::close(fd); fd = -1;
            throw std::system_error(e, std::generic_category(), "mmap failed");
        }
    }

private:
    int num_blocks{0};
    int fd{-1};
    void *base{MAP_FAILED};
    size_t map_size{0};
    Config &config;

    bool is_leader_{false};
    bool did_pin_{false};
};