.PHONY: all clone_opencv build_opencv

all: clone_opencv build_opencv

clone_opencv:
	test -d opencv || git clone https://github.com/opencv/opencv.git
	test -d opencv_contrib || git clone https://github.com/opencv/opencv_contrib.git

build_opencv:
	cd opencv && mkdir -p build && cd build && \
	cmake -GNinja \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX=../../.venv \
		-DOPENCV_ENABLE_NONFREE=ON \
		-DOPENCV_EXTRA_MODULES_PATH=../../opencv_contrib/modules \
		-DBUILD_LIST=core,features2d,xfeatures2d,photo,python3,aruco,imgcodecs,imgproc,highgui \
		-DBUILD_opencv_python3=ON \
		-DPYTHON3_EXECUTABLE=$$(which python3) \
		-DPYTHON3_INCLUDE_DIR=$$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))") \
		-DPYTHON3_LIBRARY=$$(find /usr/lib/ -name "libpython3*.so" | head -1) \
		-DPYTHON3_NUMPY_INCLUDE_DIRS=$$(python3 -c "import numpy; print(numpy.get_include())") \
		-DWITH_OPENCL=OFF \
		-DWITH_GTK=OFF \
		-DBUILD_EXAMPLES=OFF \
		-DBUILD_TESTS=OFF \
		.. && \
	ninja -j$$(nproc) && ninja install