# 正式发布

用户要求正式发布时，默认同步发布 Python 主包和所有已对外发布的语言绑定，除非用户明确限定范围。按 [发布清单](docs/publishing.md) 逐项执行，核实各公共仓库的实际版本。单个工作流成功或其他渠道显示 skipped 都不能视为全量发布完成。

Python 和原生 SDK 的两份 GitHub Release 都要在开头列出本轮各语言的安装命令与接入链接。按发布清单回读两份公开说明，核对包名和版本。

正式发布同步构建并发布 Docker Auto 镜像，版本与 Python 主包一致。linux/amd64 和 linux/arm64 都通过默认模型及离线 API 验证后才推送 Docker Hub，核实多架构标签。CUDA 镜像单独安排。

每次发布同步更新 hzkitty-web 官网的 Python 主包、各语言 SDK 安装示例、评测表和功能说明，按发布清单构建并交付网站 ZIP。浏览器 WASM 同步验证、打包，网站由用户自行部署。首次开通新的包名或发布渠道需另行确认。

# Agent Guidelines

## Keep every tracked file at or below 50 MB

GitHub rejects individual files above 100 MB and warns above 50 MB. Treat
50 MB as the hard limit for anything committed to this repository.

- Split large binary artifacts (wheels, models, archives) into volumes of at
  most 50 MB before committing:

  ```sh
  split -b 45M -d -a 2 --numeric-suffixes=0 artifact.whl artifact.whl.part
  sha256sum artifact.whl > artifact.whl.sha256
  rm artifact.whl
  ```

- Commit the `*.partNN` volumes and the `*.sha256` file. Never commit the
  combined artifact, and make sure `.gitignore` does not re-include it.
- Reassemble and verify the artifact inside the Dockerfile or build script,
  then delete the temporary combined file:

  ```dockerfile
  COPY path/to/artifact.whl.part* path/to/artifact.whl.sha256 /app/wheels/
  RUN cd /app/wheels && \
      cat artifact.whl.part* > artifact.whl && \
      sha256sum -c artifact.whl.sha256 && \
      ... use artifact.whl ... && \
      rm -rf /app/wheels
  ```

- See `docker/DockerfileSYI` for the sycl-infer wheel and
  `docker/DockerfileOpenVINO` for the OpenVINO wheel.
- If a file already above the limit has to be modified, split it in that
  change instead of growing it further.
