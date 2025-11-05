#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include <iostream>
#include <string>
#include <vector>
#include <tuple>
#include <numeric>
#include <boost/asio.hpp>
#include <boost/algorithm/string.hpp>

namespace asio = boost::asio;

using address_list_t = std::vector<boost::asio::ip::tcp::endpoint>;
using address_clusters_t = std::vector<address_list_t>; // clustered shard list

// 小工具：解析逗号分隔的整数列表，例如 "512,64,128"
inline std::vector<int> parse_int_list(const std::string& s) {
    std::vector<std::string> parts;
    boost::split(parts, s, boost::is_any_of(","), boost::token_compress_on);
    std::vector<int> out;
    out.reserve(parts.size());
    for (auto& p : parts) {
        if (p.empty()) continue;
        out.push_back(std::stoi(p));
    }
    return out;
}

struct Config
{
    std::shared_ptr<asio::io_context> io_context;

    asio::io_context &get_io_context()
    {
        return *io_context;
    }

    address_list_t server_list;
    address_list_t shard_list;          // flat shard list (backward compatible)
    address_clusters_t shard_clusters;  // clustered shard list: each inner list is a cluster

    std::string block_table_shm;
    size_t num_block_tables = 1;
    size_t block_size = 576 * 2 * 61 * 128; // Deepseek v3 MLA size with BF16 (注意：这是 BlockTable 用的字节大小)
    size_t num_blocks = 1024;
    size_t num_threads = 16;
    size_t connections_per_shard = 16;
    size_t connections_per_req = 4;
    int zmq_port = 5555;

    // KV 合并相关的参数（用于 KVCacheMerger）
    int kv_layer_num = 62;               // 层数（默认 62）
    int kv_token_num = 128;              // 每层 token 数（默认 128）
    std::vector<int> kv_dims = {512,64,128}; // 合并后各段长度，和必须等于 kv_dimension（默认 512+64+128）

    inline size_t block_table_size() const
    {
        return num_blocks * block_size;
    }

    inline size_t shm_mem_size() const
    {
        return num_block_tables * block_table_size();
    }

    inline size_t tp_size() const
    {
        // Prefer clustered setting if provided; otherwise fall back to flat list
        if (!shard_clusters.empty())
        {
            return shard_clusters.front().size();
        }
        if (!shard_list.empty())
        {
            return shard_list.size();
        }
        return 1;
    }
};

inline void print_usage(const char *program_name)
{
    std::cout << "Usage: " << program_name << " [options]\n"
              << "Options:\n"
              << "  --addr <ip:port,ip:port>                 Server IP list (7.150.8.141:9000,7.150.8.141:9001)\n"
              << "  --shard-list <grp1;grp2;...>             Shard server IPs; ';' separates clusters, ',' separates nodes in a cluster\n"
              << "                                           e.g. \"10.0.0.1:15000,10.0.0.2:15000;10.0.1.1:15000,10.0.1.2:15000\"\n"
              << "  --zmq-port <port>                        ZMQ port\n"
              << "  --block-table-shm <name>                 Shared memory name for block table\n"
              << "  --num-block-tables <num>                 Number of block tables (default: 1)\n"
              << "  --block-size <size>                      Block size with unit (e.g., 8784KB, 2196KB)\n"
              << "  --num-blocks <num>                       Number of blocks in each block table\n"
              << "  --num-threads <threads>                  Number of threads (default: 16)\n"
              << "  --num-connections <conn>                 Number of connections per shard (default: 16)\n"
              << "  --num-connections-per-req <conn>         Number of connections per req (default: 4)\n"
              << "  --kv-layers <int>                        KV layers (default: 62)\n"
              << "  --kv-tokens <int>                        KV tokens per layer (default: 128)\n"
              << "  --kv-dims <d0,d1,...>                    KV segment merged widths, comma-separated (default: 512,64,128)\n"
              << "  -h                                       Show this help message\n";
}

inline address_list_t parse_address_list(const std::string &address_str)
{
    address_list_t endpoints;
    std::vector<std::string> address_pairs;
    boost::split(address_pairs, address_str, boost::is_any_of(","), boost::token_compress_on);

    for (const auto &addr_pair : address_pairs)
    {
        if (addr_pair.empty()) continue;

        std::vector<std::string> parts;
        boost::split(parts, addr_pair, boost::is_any_of(":"), boost::token_compress_on);

        if (parts.size() != 2)
        {
            throw std::runtime_error("Invalid address format: " + addr_pair);
        }

        std::string ip = parts[0];
        int port = std::stoi(parts[1]);

        boost::asio::ip::address address = boost::asio::ip::address::from_string(ip);
        endpoints.emplace_back(address, port);
    }

    return endpoints;
}

// Parse clustered shard list where ';' separates clusters and ',' separates nodes within a cluster.
inline void parse_shard_list_grouped(const std::string &address_str,
                              address_clusters_t &out_clusters,
                              address_list_t &out_flat)
{
    out_clusters.clear();
    out_flat.clear();

    if (address_str.empty()) return;

    if (address_str.find(';') == std::string::npos)
    {
        // Old format: single cluster, comma-separated
        out_flat = parse_address_list(address_str);
        if (!out_flat.empty())
        {
            out_clusters.push_back(out_flat);
        }
        return;
    }

    // New format: multiple clusters separated by ';'
    std::vector<std::string> groups;
    boost::split(groups, address_str, boost::is_any_of(";"), boost::token_compress_on);

    for (const auto &grp : groups)
    {
        if (grp.empty()) continue;
        address_list_t eps = parse_address_list(grp);
        if (!eps.empty())
        {
            out_clusters.push_back(eps);
            // append to flat
            out_flat.insert(out_flat.end(), eps.begin(), eps.end());
        }
    }

    // If after parsing groups, we somehow got no clusters but flat had entries, normalize to one cluster.
    if (out_clusters.empty() && !out_flat.empty())
    {
        out_clusters.push_back(out_flat);
    }
}

inline Config parse_arguments(int argc, char *argv[])
{
    Config config;
    config.io_context = std::make_shared<asio::io_context>();

    try
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];

            if (arg == "--addr" && i + 1 < argc)
            {
                config.server_list = parse_address_list(argv[++i]);
            }
            else if ((arg == "--shard-list" || arg == "--shard_list") && i + 1 < argc)
            {
                std::string val = argv[++i];
                parse_shard_list_grouped(val, config.shard_clusters, config.shard_list);
            }
            else if (arg == "--block-table-shm" || arg == "--block_table_shm")
            {
                config.block_table_shm = argv[++i];
            }
            else if ((arg == "--num-block-tables" || arg == "--num_block_tables") && i + 1 < argc)
            {
                config.num_block_tables = std::stoul(argv[++i]);
            }
            else if ((arg == "--block-size" || arg == "--block_size") && i + 1 < argc)
            {
                config.block_size = std::stoul(argv[++i]);
            }
            else if ((arg == "--num-blocks" || arg == "--num_blocks") && i + 1 < argc)
            {
                config.num_blocks = std::stoul(argv[++i]);
            }
            else if ((arg == "--num-threads" || arg == "--num_threads") && i + 1 < argc)
            {
                config.num_threads = std::stoul(argv[++i]);
            }
            else if ((arg == "--num-connections" || arg == "--num_connections") && i + 1 < argc)
            {
                config.connections_per_shard = std::stoul(argv[++i]);
            }
            else if ((arg == "--num-connections-per-req" || arg == "--num_connections_per_req") && i + 1 < argc)
            {
                config.connections_per_req = std::stoul(argv[++i]);
            }
            else if ((arg == "--zmq-port" || arg == "--zmq_port") && i + 1 < argc)
            {
                config.zmq_port = std::stoul(argv[++i]);
            }
            else if ((arg == "--kv-layers" || arg == "--kv_layers") && i + 1 < argc)
            {
                config.kv_layer_num = std::stoi(argv[++i]);
            }
            else if ((arg == "--kv-tokens" || arg == "--kv_tokens") && i + 1 < argc)
            {
                config.kv_token_num = std::stoi(argv[++i]);
            }
            else if ((arg == "--kv-dims" || arg == "--kv_dims") && i + 1 < argc)
            {
                config.kv_dims = parse_int_list(argv[++i]); // e.g. "512,64,128"
            }
            else if (arg == "-h" || arg == "--help")
            {
                print_usage(argv[0]);
                exit(0);
            }
            else
            {
                std::cerr << "Unknown argument: " << arg << std::endl;
                print_usage(argv[0]);
                exit(1);
            }
        }

        if (config.server_list.empty() && config.shard_list.empty())
        {
            throw std::runtime_error("Either --addr or --shard-list must be specified");
        }

        if (config.block_table_shm.empty())
        {
            throw std::runtime_error("--block-table-shm must be specified");
        }

        if (config.num_blocks == 0)
        {
            throw std::runtime_error("--num-blocks must be specified and greater than 0");
        }

        if (config.block_size == 0)
        {
            throw std::runtime_error("--block-size must be specified and greater than 0");
        }

        if (config.kv_layer_num <= 0 || config.kv_token_num <= 0) {
            throw std::runtime_error("--kv-layers and --kv-tokens must be positive");
        }
        if (config.kv_dims.empty()) {
            throw std::runtime_error("--kv-dims must be provided (comma separated, e.g. 512,64,128)");
        }
        for (int d : config.kv_dims) {
            if (d <= 0) throw std::runtime_error("each value in --kv-dims must be positive");
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error parsing arguments: " << e.what() << std::endl;
        print_usage(argv[0]);
        exit(1);
    }

    return config;
}