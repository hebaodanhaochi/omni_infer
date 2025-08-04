// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "utils.h"

// Dump expert mapping data to a CSV file
void CSVExporter::dump_expert_mapping_to_file(
    const std::string &filename, void *expert_mapping,
    const std::vector<int64_t> &expert_mapping_shape, int layer_id,
    bool append) {

    int64_t num_rows = expert_mapping_shape[0];
    int64_t num_cols = expert_mapping_shape[1];
    int32_t *expert_data = static_cast<int32_t *>(expert_mapping);

    // Allocate host memory
    std::vector<int32_t> host_data(num_rows * num_cols);

    // Copy data from NPU to host
    aclError ret = aclrtMemcpy(
        host_data.data(), host_data.size() * sizeof(int32_t), expert_data,
        host_data.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);

    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error("Failed to copy data from NPU to host: " +
                                 std::to_string(ret));
    }

    // Open file in append or overwrite mode based on append parameter
    std::ofstream outfile;
    if (append) {
        outfile.open(filename, std::ios::app);
    } else {
        outfile.open(filename);
    }

    if (!outfile.is_open()) {
        throw std::runtime_error("Failed to open file: " + filename);
    }

    // Generate label automatically using layer_id
    std::string label = "Layer " + std::to_string(layer_id);

    // Add a separator comment line in CSV format
    outfile << "# New Tensor Data," << label << "," << num_rows << "x"
            << num_cols << "\n";

    // Write the data matrix
    for (int64_t i = 0; i < num_rows; i++) {
        for (int64_t j = 0; j < num_cols; j++) {
            outfile << host_data[i * num_cols + j];
            if (j < num_cols - 1)
                outfile << ",";
        }
        outfile << "\n";
    }

    // Add an empty line as a visual separator
    outfile << "\n";

    outfile.close();

    // Output status message
    std::cout << "Expert mapping data " << (append ? "appended" : "dumped")
              << " to file: " << filename << " for layer " << layer_id
              << std::endl;
}

// Dump variables to a CSV file
void CSVExporter::dump_variables_to_csv(const std::string &filename, int E_non,
                                        int E_red_pos, int E_red,
                                        int frozen_map_value, bool append) {

    // Open file in append or overwrite mode based on append parameter
    std::ofstream outfile;
    if (append) {
        outfile.open(filename, std::ios::app);
    } else {
        outfile.open(filename);
    }

    if (!outfile.is_open()) {
        throw std::runtime_error("Failed to open file: " + filename);
    }

    // Write header if not in append mode
    if (!append) {
        outfile << "variable,value" << std::endl;
    }

    // Write variable data
    outfile << "E_non," << E_non << std::endl;
    outfile << "E_red_pos," << E_red_pos << std::endl;
    outfile << "E_red," << E_red << std::endl;
    outfile << "frozen_map_value," << frozen_map_value << std::endl;

    // Add an empty line as a separator
    outfile << std::endl;

    outfile.close();

    // Output status message
    std::cout << "Variables " << (append ? "appended" : "dumped")
              << " to CSV file: " << filename << std::endl;
}

// Append a frequency table to a CSV file
bool CSVExporter::append_table_to_csv(
    const std::vector<std::vector<int>> &freq_table,
    const std::string &filename, char delimiter,
    const std::string &matrix_separator, const std::string &header) {

    // Open file in append mode
    std::ofstream outfile(filename, std::ios::app);
    if (!outfile.is_open()) {
        std::cerr << "Error: Could not open file " << filename
                  << " for appending." << std::endl;
        return false;
    }

    // Add optional header or separator
    if (!header.empty()) {
        outfile << header << std::endl;
    }

    // Write matrix data
    for (const auto &row : freq_table) {
        for (size_t i = 0; i < row.size(); ++i) {
            outfile << row[i];
            if (i < row.size() - 1) {
                outfile << delimiter;
            }
        }
        outfile << std::endl;
    }

    // Add matrix separator
    outfile << matrix_separator;
    outfile.close();
    return true;
}