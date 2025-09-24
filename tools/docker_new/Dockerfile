# The omni-infer Dockerfile is used to construct omni-infer image.

ARG BASE_IMAGE=openeuler/openeuler:22.03-lts-sp4

#################### BASE BUILD IMAGE ####################
FROM ${BASE_IMAGE} AS base

ARG HTTP_PROXY=""
ARG PIP_INDEX_URL
ARG PIP_TRUSTED_HOST

ENV http_proxy=${HTTP_PROXY}
ENV https_proxy=${HTTP_PROXY}

# OpenEuler repo
COPY openEuler.repo /etc/yum.repos.d/openEuler.repo

# Install Python and other dependencies
RUN yum install -y python3 python3-pip
RUN yum -y groupinstall "Development Tools"
RUN pip3 install -i ${PIP_INDEX_URL} --trusted-host ${PIP_TRUSTED_HOST} setuptools requests wheel

#################### BASE BUILD IMAGE ####################

#################### CANN Pytorch BUILD IMAGE ####################
FROM base AS cann_pytorch

WORKDIR /workspace
RUN mkdir -p /workspace/copy_data
COPY Ascend-cann*run /workspace/copy_data/

RUN cd /workspace/copy_data \
    && chmod +x *.run \
    && TOOLKITFILE=$(find ./ -name "Ascend-cann-toolkit_*.run" -type f) \
    && echo y | $TOOLKITFILE --install \
    && echo 'source /usr/local/Ascend/ascend-toolkit/set_env.sh' >> ~/.bashrc \
    && source ~/.bashrc \
    && KERNELFILE=$(find ./ -name "Ascend-cann-kernels*.run" -type f) \
    && echo y | $KERNELFILE --install \
    && NNALFILE=$(find ./ -name "Ascend-cann-nnal*.run" -type f) \
    && echo y | $NNALFILE --install \
    && echo "source /usr/local/Ascend/nnal/atb/set_env.sh" >> ~/.bashrc \
    && source ~/.bashrc \
    && rm -rf /workspace/copy_data

ARG PIP_INDEX_URL
ARG PIP_TRUSTED_HOST
RUN pip3 install -i ${PIP_INDEX_URL} --trusted-host ${PIP_TRUSTED_HOST} torch_npu

CMD ["/bin/bash"]
#################### CANN Pytorch BUILD IMAGE ####################