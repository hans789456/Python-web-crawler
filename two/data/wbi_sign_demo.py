# -*- coding: utf-8 -*-
# B站 WBI 签名评论爬取框架
# 当评论接口返回 -352 时使用此方法


import hashlib
import time
import requests
from urllib.parse import urlencode

def get_wbi_keys():
    """获取WBI签名密钥"""
    url = 'https://api.bilibili.com/x/web-interface/nav'
    resp = requests.get(url, headers=HEADERS)
    data = resp.json()['data']
    img_key = data['wbi_img']['img_url'].split('/')[-1].split('.')[0]
    sub_key = data['wbi_img']['sub_url'].split('/')[-1].split('.')[0]
    mixin = img_key + sub_key
    return mixin[:32]  # 取前32位作为盐值

def encode_wbi(params, salt):
    """对参数进行WBI签名"""
    # 1. 按key排序
    sorted_params = sorted(params.items())
    # 2. 拼接参数字符串
    query = urlencode(sorted_params)
    # 3. 拼接盐值后计算MD5
    w_rid = hashlib.md5((query + salt).encode()).hexdigest()
    return w_rid

def fetch_comments_with_wbi(oid, page=1):
    """使用WBI签名获取视频评论"""
    salt = get_wbi_keys()
    params = {
        'oid': oid,
        'type': 1,
        'mode': 3,
        'pn': page,
        'ps': 20,
        'sort': 1,  # 按热度排序
        'wts': int(time.time()),
    }
    params['w_rid'] = encode_wbi(params, salt)

    url = 'https://api.bilibili.com/x/v2/reply/wbi/main'
    resp = requests.get(url, params=params, headers=HEADERS)
    return resp.json()

# 使用示例
# comments = fetch_comments_with_wbi(oid=116951137388659, page=1)
# print(comments)
