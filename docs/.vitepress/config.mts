import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitepress'
import { detectLocalImageTone } from './imageTone'

const PUBLIC_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../public')

export default defineConfig({
  lang: 'zh-CN',
  title: 'Skywhale',
  description: 'Skywhale',
  cleanUrls: true,
  markdown: {
    math: true,
    languageAlias: {
      cuda: 'cpp',
    },
    config(md) {
      const defaultImage = md.renderer.rules.image
      md.renderer.rules.image = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        const src = token.attrGet('src') || ''
        const tone = detectLocalImageTone(PUBLIC_DIR, src)
        if (tone) {
          token.attrSet('data-img-tone', tone)
        }
        return defaultImage
          ? defaultImage(tokens, idx, options, env, self)
          : self.renderToken(tokens, idx, options)
      }
    },
  },
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '文章', link: '/posts/2026-11-12-ai-infra-quantization' },
    ],
    sidebar: {
      '/posts/': [
        {
          text: '文章',
          items: [
            { text: 'AI Infra 中的量化：几个基本概念和几种做法', link: '/posts/2026-11-12-ai-infra-quantization' },
            { text: 'Taichi DSL 论文阅读笔记', link: '/posts/2026-11-07-taichi-dsl-notes' },
            { text: 'DeepSeek V4.1 Flash 架构设计学习：Engram，查表换计算', link: '/posts/2026-11-03-deepseek-v4-1-engram' },
            { text: 'DeepSeek V4.1 Flash 为什么解耦 prefill 与 decode', link: '/posts/2026-11-02-deepseek-v4-1-pd-disaggregation' },
            { text: '残差连接、超连接（HC）与流形约束超连接（mHC）', link: '/posts/2026-10-29-residual-hc-mhc' },
            { text: 'RTX 4060 上的矩阵乘法 CUDA Kernel 优化', link: '/posts/2026-10-23-rtx4060-cuda-gemm' },
          ],
        },
      ],
    },
    outline: {
      level: [2, 3],
      label: '目录',
    },
    docFooter: {
      prev: '上一篇',
      next: '下一篇',
    },
    search: {
      provider: 'local',
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/skywhale4' },
    ],
    returnToTopLabel: '回到顶部',
    sidebarMenuLabel: '文章列表',
    darkModeSwitchLabel: '主题',
  },
})
