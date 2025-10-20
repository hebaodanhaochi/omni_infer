#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <functional>

using shape_t = std::vector<size_t>;
using block_t = std::vector<shape_t>;

int main()
{
    size_t num_blocks = 1024;
    size_t num_layers = 62;
    size_t block_size = 128;
    size_t dims[] = {512, 64, 128};
    block_t blocks = {
        {num_layers, num_blocks, block_size, dims[0]},
        {num_layers, num_blocks, block_size, dims[1]},
        {num_layers, num_blocks, block_size, dims[2]},
    };
    std::cout << blocks.size() << std::endl;

    std::vector<size_t> products;
    std::transform(blocks.begin(), blocks.end(), std::back_inserter(products), [](const shape_t &block) {
        return std::accumulate(block.begin(), block.end(), 1ULL, std::multiplies<size_t>());
    });

    for (size_t i = 0; i < products.size(); ++i) {
        std::cout << "Block " << i << " product: " << products[i] << std::endl;
    }
}