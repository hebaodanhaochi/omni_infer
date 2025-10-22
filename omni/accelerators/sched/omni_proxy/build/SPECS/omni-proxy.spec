Name:           omni-proxy
Version:        1.0
Release:        1%{?dist}
Summary:        Nginx custom global proxy modules

%{!?ngx_version:%global ngx_version 1.28.0}

License:        MIT
Source0:        nginx-%{ngx_version}.tar.gz
Source1:        omni_proxy.tar.gz

BuildRequires:  gcc make zlib-devel pcre-devel openssl-devel

Conflicts:      nginx

%description
Custom global proxy modules for Nginx, built for PD Disaggregation.

%prep
%setup -q -c -T -a 0
%setup -q -c -n %{name}-%{version} -D -T -a 1

%build
cd %{_builddir}/%{name}-%{version}/nginx-%{ngx_version}
CFLAGS="-O2 -g" ./configure --sbin-path=/usr/sbin/nginx \
    --add-dynamic-module=../omni_proxy/modules \
    --add-dynamic-module=../global_proxy/modules/ngx_http_set_request_id_module \
    --with-http_v2_module \
    --with-stream
make -j 4
make modules

%install
mkdir -p %{buildroot}/usr/sbin
cp nginx-%{ngx_version}/objs/nginx %{buildroot}/usr/sbin/nginx

mkdir -p %{buildroot}/usr/local/nginx/
cp -a nginx-%{ngx_version}/conf  %{buildroot}/usr/local/nginx/
cp -a nginx-%{ngx_version}/html  %{buildroot}/usr/local/nginx/
cp -a nginx-%{ngx_version}/objs/nginx %{buildroot}/usr/local/nginx/nginx
mkdir -p %{buildroot}/usr/local/nginx/logs/
mkdir -p %{buildroot}/usr/local/nginx/modules/
cp nginx-%{ngx_version}/objs/*.so %{buildroot}/usr/local/nginx/modules/

%files
/usr/sbin/nginx
/usr/local/nginx/nginx
/usr/local/nginx/conf/*
/usr/local/nginx/html/*
%dir /usr/local/nginx/logs
/usr/local/nginx/modules/*.so

%changelog
* Wed Jul 31 2025 Huawei - 1.0-1
- Initial build
