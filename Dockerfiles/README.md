# Dockerfiles

## General

This directory contains the Dockerfiles that are used to set up the images in the gitlab registry.

The files labeled `ci-*` are used to build the `registry.gitlab.com/materials-modeling/hiphive` image, which is used to run the [CI](../.gitlab-ci.yml`).

The `shengbte` and `phono3py` images can be used to run [shengBTE](http://www.shengbte.org/) and [phono3py](https://atztogo.github.io/phono3py/), respectively, avoiding the hassle of compiling and installing these packages manually.

Provided a local docker installation is available these images can be pulled from the gitlab registry and run locally.
To pull for example the shengbte image run
```shell
sudo docker pull registry.gitlab.com/materials-modeling/hiphive/shengbte
```
To launch an interactive (`-i`) instance of the image
```shell
sudo docker run -it -v $PWD:/data registry.gitlab.com/materials-modeling/hiphive/shengbte /bin/bash
```
Here, the current directory (`PWD`) will be mounted in the instance at the `/data` mount point.
After executing the command you will be operate this instance from the command line (`/bin/bash` and `-t`).
Note that any changes are restricted to the instance and will be lost after the session is terminated.
This does not include changes to the mounted directory of course.
