# The omni-infer Dockerfile is used to construct omni-infer image.

ARG BASE_IMAGE=openeuler/openeuler:22.03-lts-sp4

# PIP supports fetching the packages from custom indexes
ARG PIP_INDEX_URL
ARG PIP_TRUSTED_HOST

ARG HTTP_PROXY=""

#################### BASE BUILD IMAGE ####################
FROM ${BASE_IMAGE}

# OpenEuler repo
COPY openEuler.repo /etc/yum.repos.d/openEuler.repo

# Http proxy
ENV http_proxy=${HTTP_PROXY}
ENV https_proxy=${HTTP_PROXY}

# Install Python and other dependencies
RUN yum install -y python3 python3-pip \
    && pip3 install -i ${PIP_INDEX_URL} --trusted-host ${PIP_TRUSTED_HOST} --upgrade setuptools requests wheel

CMD ["/bin/bash"]
#################### BASE BUILD IMAGE ####################