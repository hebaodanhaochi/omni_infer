// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#ifndef UTILS_H
#define UTILS_H

#include "acl/acl.h"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

class CSVExporter {
  public:
    CSVExporter() = default;
    ~CSVExporter() = default;

    /**
     * @brief Exports expert mapping data to a CSV file
     *
     * @param filename The name of the file
     * @param expert_mapping Pointer to expert mapping data
     * @param expert_mapping_shape Shape of the data
     * @param layer_id Layer ID
     * @param append Whether to append to the file
     */
    void dump_expert_mapping_to_file(
        const std::string &filename, void *expert_mapping,
        const std::vector<int64_t> &expert_mapping_shape, int layer_id,
        bool append = false);

    /**
     * @brief Exports variables to a CSV file
     *
     * @param filename The name of the file
     * @param E_non New redundant expert ID
     * @param E_red_pos Redundant expert position
     * @param E_red Original redundant expert ID
     * @param frozen_map_value Frozen mapping value
     * @param append Whether to append to the file
     */
    void dump_variables_to_csv(const std::string &filename, int E_non,
                               int E_red_pos, int E_red, int frozen_map_value,
                               bool append = false);

    /**
     * @brief Appends table data to a CSV file
     *
     * @param freq_table Frequency table data
     * @param filename The name of the file
     * @param delimiter Delimiter character
     * @param matrix_separator Matrix separator string
     * @param header Header string
     * @return True if successful, false otherwise
     */
    bool append_table_to_csv(const std::vector<std::vector<int>> &freq_table,
                             const std::string &filename, char delimiter = ',',
                             const std::string &matrix_separator = "\n",
                             const std::string &header = "");
};

// Other utility functions or classes can be added here

#endif // UTILS_H