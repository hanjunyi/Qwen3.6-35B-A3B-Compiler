#ifndef SERVER_LAST_TOKEN_2048_QWEN_H
#define SERVER_LAST_TOKEN_2048_QWEN_H
#include "./xdma_lib/half.hpp"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
using half_float::half;
#if defined(_WIN32) || defined(_WIN64)
    #include <WinSock2.h> // windows平台网络库头文件
    #include <WS2tcpip.h>
    #pragma comment(lib, "ws2_32.lib") // 库文件
#else
    #include <unistd.h>
    #include <sys/socket.h>
    #include <netinet/in.h>
    #include <arpa/inet.h>
#endif

#include <iostream>
#include <string>
#include <map>

#include "./HBM_ELEMENTWISE/HBM_elementwise.h"
#include "./HBM_LN/HBM_ln.h"
#include "./HBM_MVM_BN/HBM_mvm_bn.h"
#include "./HBM_MVM_BN_Argmax/HBM_mvm_bn_argmax.h"

#if defined(_WIN32) || defined(_WIN64)
    #include "./xdma_lib/xdma_rw.h"
    #include "./xdma_lib/xdma_public.h"
    #include "./xdma_lib/rt_lib.h"
#else
    #include "./xdma_rw_linux.h"
#endif
#include "./xdma_lib/read_file.cpp"

#include "./vocab_trans.h"

// modified by hanjunyi, mtp: use the platform's native XDMA device handle type.
#if defined(_WIN32) || defined(_WIN64)
typedef HANDLE FPGA_HBM_DEVICE_HANDLE;
#else
typedef char *FPGA_HBM_DEVICE_HANDLE;
#endif

#if defined(_WIN32) || defined(_WIN64)
    #ifdef AUX_SWITCH
    #include "./rw_cmd/qwen3-8b/qwen3_all_block_1126_0954_win_aux.h"
    // #include "./rw_cmd/qwen3-8b/qwen3_all_block_1126_0954_win_aux-single-hbm.h"
    #else
    #include "./rw_cmd/qwen3-8b/qwen3_all_block_1126_0954_win-mtp.h"
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1449.h" //2048  ok
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1724.h" //2050  ok
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1731.h" //3072  ok
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1742.h" //4000 ok
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0729_0909.h" //4050
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1844.h" //4080.h not ok 长推理死循环
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1926.h" //4081 not ok 长推理死循环
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1922.h" //4082 not ok 长推理死循环
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1917.h" //4084 not ok 长推理死循环
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1913.h" //4085
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1734.h" //4090 not ok 第一个token就错了
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1125.h" //8192
        // #include "./rw_cmd/qwen3-8b-test/qwen3_block_ohbm_test_0728_1524.h" //4096
    #endif
#else
    #ifdef AUX_SWITCH
        #include "./rw_cmd/qwen3-8b/qwen3_all_block_1126_0954_linux_aux.h"
        // #include "./rw_cmd/qwen3-8b/qwen3_all_block_1126_0954_linux_aux-single-hbm.h"
    #else
        #include "./rw_cmd/qwen3-8b/qwen3_all_block_1126_0954_linux.h"
    #endif
#endif

#define MAX_TOKEN_COUNT 8192
#define MAX_BUFFER_SIZE MAX_TOKEN_COUNT*10 // 每个token按10算
#define EMBEDDINGS_TOKEN_LEN 151936
#define EMBEDDINGS_DIMENSION 4096
#define UINT32_BYTE_SIZE sizeof(uint32_t)
uint16_t embeddings[EMBEDDINGS_TOKEN_LEN * EMBEDDINGS_DIMENSION];

#define TIME_S_TO_NS 1000000000

void uint16_to_half(uint16_t *data_in, int data_size, half_float::half *half_out)
{
    for (int i = 0; i < data_size; i = i + 1)
        half_out[i] = *(half_float::half *)&data_in[i];
}

void half_to_uint16(half_float::half *half_in, int data_size, uint16_t *data_out)
{
    for (int i = 0; i < data_size; i = i + 1)
        data_out[i] = *(uint16_t *)&half_in[i];
}

void read_bin(const char *bin_file, int size)
{
    FILE *fp1 = fopen(bin_file, "rb");
    if (fp1 == NULL)
    {
        printf("Can't open file: %s\n", bin_file);
    }
    fread(embeddings, sizeof(uint16_t), size, fp1);
    fclose(fp1);
}

void read_bin_split(const char *prefix_path, int numb)
{
    int token_len = EMBEDDINGS_TOKEN_LEN;
    int dim = EMBEDDINGS_DIMENSION;
    int block = token_len / numb;
    char bin_file[100];
    for (int i = 0; i < numb; i++)
    {
        sprintf(bin_file, "%s/Embedding_%02d-of-%02d.bin", prefix_path, i + 1, numb);
        FILE *fp1 = fopen(bin_file, "rb");
        if (fp1 == NULL)
        {
            printf("Can't open file: %s\n", bin_file);
        }
        fread(&embeddings[block * dim * i], sizeof(uint16_t), block * dim, fp1);
        fclose(fp1);
    }
}

void set_inputs(uint16_t *data, int index, int offset)
{
    int dim = EMBEDDINGS_DIMENSION;
    memcpy(data + (offset * dim), &embeddings[dim * index], dim * sizeof(uint16_t));
}

void General_Map_Feature_Data_LN_demo(struct FPGA_HBM_LN_cfg cfg, int Height, int Width, int CH, uint16_t *in, int *mem[])
{
    for (int i = 0; i < Height; i++)
    {
        for (int j = 0; j < Width; j++)
        {
            for (int k = 0; k < CH; k = k + L_Tout)
            {
                int tmp[MAX_DAT_DW * L_Tout / 32 * 2] = {0};
                for (int kk = k; kk < k + L_Tout; kk++)
                {
                    if (kk < CH)
                        tmp[kk - k] = in[i * cfg.Win * cfg.CHin + j * cfg.CHin + kk] & 0x0000ffff;
                    else
                        tmp[kk - k] = 0;
                }
                for (int m = 0; m < MAX_DAT_DW * L_Tout / 32; m++)
                    mem[Height * Width * (k / L_Tout) + i * Width + j][m] = (tmp[2 * m + 1] << MAX_DAT_DW) + tmp[2 * m];
            }
        }
    }
}

void General_Map_Feature_Data_ELEMENTWISE_demo(struct FPGA_HBM_ELEMENTWISE_cfg cfg, int Height, int Width, int CH, uint16_t *in, int *mem[])
{
    for (int i = 0; i < Height; i++)
    {
        for (int j = 0; j < Width; j++)
        {
            for (int k = 0; k < CH; k = k + L_Tout)
            {
                int tmp[MAX_DAT_DW * L_Tout / 32 * 2] = {0};
                for (int kk = k; kk < k + L_Tout; kk++)
                {
                    if (kk < CH)
                        tmp[kk - k] = in[i * cfg.Win * cfg.CHin + j * cfg.CHin + kk] & 0x0000ffff;
                    else
                        tmp[kk - k] = 0;
                }
                for (int m = 0; m < MAX_DAT_DW * L_Tout / 32; m++)
                    mem[Height * Width * (k / L_Tout) + i * Width + j][m] = (tmp[2 * m + 1] << MAX_DAT_DW) + tmp[2 * m];
            }
        }
    }
}

void DAT_IN_TRANS_FUNCTION_LN_demo(struct FPGA_HBM_LN_cfg cfg, uint16_t *dat_in, int *HBM[])
{
    int **dat_in_mem = (int **)malloc(sizeof(int *) * Tb * cfg.Hin * cfg.Win * cfg.CHin_div_LTout);
    for (int i = 0; i < cfg.Hin * cfg.Win * cfg.CHin_div_LTout; i++)
    {
        dat_in_mem[i] = (int *)malloc(sizeof(int) * MAX_DAT_DW * L_Tout / 32);
        if (dat_in_mem[i] == NULL)
        {
            printf("fail to malloc dat_in_mem \n");
        }
    }

    int ***tp_dat_in_mem = (int ***)malloc(sizeof(int **) * Tb);
    for (int i = 0; i < Tb; i++)
    {
        tp_dat_in_mem[i] = (int **)malloc(sizeof(int *) * cfg.Win * cfg.Hin * cfg.CHin_div_LTout);
        for (int j = 0; j < cfg.Win * cfg.Hin * cfg.CHin_div_LTout; j++)
        {
            tp_dat_in_mem[i][j] = (int *)malloc(sizeof(int) * MAX_DAT_DW * L_Tout / 32);
            if (tp_dat_in_mem[i][j] == NULL)
            {
                printf("fail to malloc tp_dat_in_mem \n");
            }
        }
    }

    for (int b = 0; b < Tb; b++)
        General_Map_Feature_Data_LN_demo(cfg, cfg.Hin, cfg.Win, cfg.CHin, dat_in, tp_dat_in_mem[b]);

    for (int b = 0; b < Tb; b++)
    {
        for (int i = 0; i < cfg.Win * cfg.Hin * cfg.CHin_div_LTout; i++)
        {
            for (int j = 0; j < MAX_DAT_DW * L_Tout / 32; j++)
                dat_in_mem[b * cfg.Win * cfg.Hin * cfg.CHin_div_LTout + i][j] = tp_dat_in_mem[b][i][j];
        }
    }

    for (int i = 0; i < Tb * cfg.Win * cfg.Hin * cfg.CHin_div_LTout; i++)
    {
        for (int j = 0; j < MAX_DAT_DW * L_Tout / 32; j++)
        {
            if (j >= 8 * 0 & j < 8 * 1)
                HBM[0][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 0)] = dat_in_mem[i][j];
            if (j >= 8 * 1 & j < 8 * 2)
                HBM[1][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 1)] = dat_in_mem[i][j];
            if (j >= 8 * 2 & j < 8 * 3)
                HBM[2][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 2)] = dat_in_mem[i][j];
            if (j >= 8 * 3 & j < 8 * 4)
                HBM[3][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 3)] = dat_in_mem[i][j];
            if (j >= 8 * 4 & j < 8 * 5)
                HBM[4][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 4)] = dat_in_mem[i][j];
            if (j >= 8 * 5 & j < 8 * 6)
                HBM[5][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 5)] = dat_in_mem[i][j];
            if (j >= 8 * 6 & j < 8 * 7)
                HBM[6][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 6)] = dat_in_mem[i][j];
            if (j >= 8 * 7 & j < 8 * 8)
                HBM[7][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 7)] = dat_in_mem[i][j];
            if (j >= 8 * 8 & j < 8 * 9)
                HBM[8][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 8)] = dat_in_mem[i][j];
            if (j >= 8 * 9 & j < 8 * 10)
                HBM[9][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 9)] = dat_in_mem[i][j];
            if (j >= 8 * 10 & j < 8 * 11)
                HBM[10][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 10)] = dat_in_mem[i][j];
            if (j >= 8 * 11 & j < 8 * 12)
                HBM[11][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 11)] = dat_in_mem[i][j];
            if (j >= 8 * 12 & j < 8 * 13)
                HBM[12][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 12)] = dat_in_mem[i][j];
            if (j >= 8 * 13 & j < 8 * 14)
                HBM[13][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 13)] = dat_in_mem[i][j];
            if (j >= 8 * 14 & j < 8 * 15)
                HBM[14][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 14)] = dat_in_mem[i][j];
            if (j >= 8 * 15 & j < 8 * 16)
                HBM[15][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 15)] = dat_in_mem[i][j];
            if (j >= 8 * 16 & j < 8 * 17)
                HBM[16][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 16)] = dat_in_mem[i][j];
            if (j >= 8 * 17 & j < 8 * 18)
                HBM[17][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 17)] = dat_in_mem[i][j];
            if (j >= 8 * 18 & j < 8 * 19)
                HBM[18][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 18)] = dat_in_mem[i][j];
            if (j >= 8 * 19 & j < 8 * 20)
                HBM[19][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 19)] = dat_in_mem[i][j];
            if (j >= 8 * 20 & j < 8 * 21)
                HBM[20][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 20)] = dat_in_mem[i][j];
            if (j >= 8 * 21 & j < 8 * 22)
                HBM[21][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 21)] = dat_in_mem[i][j];
            if (j >= 8 * 22 & j < 8 * 23)
                HBM[22][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 22)] = dat_in_mem[i][j];
            if (j >= 8 * 23 & j < 8 * 24)
                HBM[23][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 23)] = dat_in_mem[i][j];
            if (j >= 8 * 24 & j < 8 * 25)
                HBM[24][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 24)] = dat_in_mem[i][j];
            if (j >= 8 * 25 & j < 8 * 26)
                HBM[25][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 25)] = dat_in_mem[i][j];
            if (j >= 8 * 26 & j < 8 * 27)
                HBM[26][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 26)] = dat_in_mem[i][j];
            if (j >= 8 * 27 & j < 8 * 28)
                HBM[27][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 27)] = dat_in_mem[i][j];
            if (j >= 8 * 28 & j < 8 * 29)
                HBM[28][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 28)] = dat_in_mem[i][j];
            if (j >= 8 * 29 & j < 8 * 30)
                HBM[29][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 29)] = dat_in_mem[i][j];
            if (j >= 8 * 30 & j < 8 * 31)
                HBM[30][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 30)] = dat_in_mem[i][j];
            if (j >= 8 * 31 & j < 8 * 32)
                HBM[31][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 31)] = dat_in_mem[i][j];
        }
    }

    // Free malloc
    free(dat_in_mem);
    dat_in_mem = NULL;
    free(tp_dat_in_mem);
    tp_dat_in_mem = NULL;
}

void DAT_IN_TRANS_FUNCTION_ELEMENTWISE_demo(struct FPGA_HBM_ELEMENTWISE_cfg cfg, uint16_t *dat_in, int *HBM[])
{
    // bit [`MAX_DAT_DW*`L_Tout*`Tb-1:0] dat_in_mem [`Hin*`Win*`CHin_div_LTout];
    int **dat_in_mem = (int **)malloc(sizeof(int *) * Tb * cfg.Hin * cfg.Win * cfg.CHin_div_LTout);
    for (int i = 0; i < cfg.Hin * cfg.Win * cfg.CHin_div_LTout; i++)
    {
        dat_in_mem[i] = (int *)malloc(sizeof(int) * MAX_DAT_DW * L_Tout / 32);
        if (dat_in_mem[i] == NULL)
        {
            printf("fail to malloc dat_in_mem \n");
        }
    }

    // bit [`MAX_DAT_DW*`L_Tout-1:0] tp_dat_in_mem[`Tb][`Win*`Hin*`CHin_div_LTout];
    int ***tp_dat_in_mem = (int ***)malloc(sizeof(int **) * Tb);
    for (int i = 0; i < Tb; i++)
    {
        tp_dat_in_mem[i] = (int **)malloc(sizeof(int *) * cfg.Win * cfg.Hin * cfg.CHin_div_LTout);
        for (int j = 0; j < cfg.Win * cfg.Hin * cfg.CHin_div_LTout; j++)
        {
            tp_dat_in_mem[i][j] = (int *)malloc(sizeof(int) * MAX_DAT_DW * L_Tout / 32);
            if (tp_dat_in_mem[i][j] == NULL)
            {
                printf("fail to malloc tp_dat_in_mem \n");
            }
        }
    }

    // dat_in
    for (int b = 0; b < Tb; b++)
        General_Map_Feature_Data_ELEMENTWISE_demo(cfg, cfg.Hin, cfg.Win, cfg.CHin, dat_in, tp_dat_in_mem[b]);

    for (int b = 0; b < Tb; b++)
    {
        for (int i = 0; i < cfg.Win * cfg.Hin * cfg.CHin_div_LTout; i++)
        {
            for (int j = 0; j < MAX_DAT_DW * L_Tout / 32; j++)
                dat_in_mem[b * cfg.Win * cfg.Hin * cfg.CHin_div_LTout + i][j] = tp_dat_in_mem[b][i][j];
        }
    }

    for (int i = 0; i < Tb * cfg.Win * cfg.Hin * cfg.CHin_div_LTout; i++) // depth
    {
        for (int j = 0; j < MAX_DAT_DW * L_Tout / 32; j++) // 8192bit/32bit = 256
        {
            if (j >= 8 * 0 & j < 8 * 1)
                HBM[0][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 0)] = dat_in_mem[i][j];
            if (j >= 8 * 1 & j < 8 * 2)
                HBM[1][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 1)] = dat_in_mem[i][j];
            if (j >= 8 * 2 & j < 8 * 3)
                HBM[2][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 2)] = dat_in_mem[i][j];
            if (j >= 8 * 3 & j < 8 * 4)
                HBM[3][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 3)] = dat_in_mem[i][j];
            if (j >= 8 * 4 & j < 8 * 5)
                HBM[4][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 4)] = dat_in_mem[i][j];
            if (j >= 8 * 5 & j < 8 * 6)
                HBM[5][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 5)] = dat_in_mem[i][j];
            if (j >= 8 * 6 & j < 8 * 7)
                HBM[6][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 6)] = dat_in_mem[i][j];
            if (j >= 8 * 7 & j < 8 * 8)
                HBM[7][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 7)] = dat_in_mem[i][j];
            if (j >= 8 * 8 & j < 8 * 9)
                HBM[8][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 8)] = dat_in_mem[i][j];
            if (j >= 8 * 9 & j < 8 * 10)
                HBM[9][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 9)] = dat_in_mem[i][j];
            if (j >= 8 * 10 & j < 8 * 11)
                HBM[10][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 10)] = dat_in_mem[i][j];
            if (j >= 8 * 11 & j < 8 * 12)
                HBM[11][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 11)] = dat_in_mem[i][j];
            if (j >= 8 * 12 & j < 8 * 13)
                HBM[12][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 12)] = dat_in_mem[i][j];
            if (j >= 8 * 13 & j < 8 * 14)
                HBM[13][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 13)] = dat_in_mem[i][j];
            if (j >= 8 * 14 & j < 8 * 15)
                HBM[14][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 14)] = dat_in_mem[i][j];
            if (j >= 8 * 15 & j < 8 * 16)
                HBM[15][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 15)] = dat_in_mem[i][j];
            if (j >= 8 * 16 & j < 8 * 17)
                HBM[16][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 16)] = dat_in_mem[i][j];
            if (j >= 8 * 17 & j < 8 * 18)
                HBM[17][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 17)] = dat_in_mem[i][j];
            if (j >= 8 * 18 & j < 8 * 19)
                HBM[18][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 18)] = dat_in_mem[i][j];
            if (j >= 8 * 19 & j < 8 * 20)
                HBM[19][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 19)] = dat_in_mem[i][j];
            if (j >= 8 * 20 & j < 8 * 21)
                HBM[20][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 20)] = dat_in_mem[i][j];
            if (j >= 8 * 21 & j < 8 * 22)
                HBM[21][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 21)] = dat_in_mem[i][j];
            if (j >= 8 * 22 & j < 8 * 23)
                HBM[22][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 22)] = dat_in_mem[i][j];
            if (j >= 8 * 23 & j < 8 * 24)
                HBM[23][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 23)] = dat_in_mem[i][j];
            if (j >= 8 * 24 & j < 8 * 25)
                HBM[24][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 24)] = dat_in_mem[i][j];
            if (j >= 8 * 25 & j < 8 * 26)
                HBM[25][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 25)] = dat_in_mem[i][j];
            if (j >= 8 * 26 & j < 8 * 27)
                HBM[26][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 26)] = dat_in_mem[i][j];
            if (j >= 8 * 27 & j < 8 * 28)
                HBM[27][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 27)] = dat_in_mem[i][j];
            if (j >= 8 * 28 & j < 8 * 29)
                HBM[28][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 28)] = dat_in_mem[i][j];
            if (j >= 8 * 29 & j < 8 * 30)
                HBM[29][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 29)] = dat_in_mem[i][j];
            if (j >= 8 * 30 & j < 8 * 31)
                HBM[30][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 30)] = dat_in_mem[i][j];
            if (j >= 8 * 31 & j < 8 * 32)
                HBM[31][i * HBM_AXI_DATA_WIDTH / 32 + (j - 8 * 31)] = dat_in_mem[i][j];
        }
    }

    // Free malloc
    free(dat_in_mem);
    dat_in_mem = NULL;
    free(tp_dat_in_mem);
    tp_dat_in_mem = NULL;
}

#if defined(_WIN32) || defined(_WIN64)
    // ************************ windows ************************ //
    typedef void (*Module)(HANDLE &, int, int);
    typedef void (*Module_Stream)(HANDLE &, int, int);

    double getSystemTimeNs()
    {
        LARGE_INTEGER m_freq;
        if (!QueryPerformanceFrequency(&m_freq))
        {
            // 硬件不支持高精度计数器
            m_freq.QuadPart = 0;
        }
        if (m_freq.QuadPart == 0)
            return 0;

        LARGE_INTEGER counter;
        QueryPerformanceCounter(&counter);

        // 计算纳秒：(counter * 1e9) / frequency
        // 避免溢出
        return (unsigned long long)(counter.QuadPart) * (double)TIME_S_TO_NS / (unsigned long long)m_freq.QuadPart;
    }

    void send_inputs(HANDLE h2cx_device, BYTE *write_data, uint64_t dat_in_addr, DWORD bin_data_size)
    {
        if (h2cx_device == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "send_inputs failed: h2cx_device is INVALID_HANDLE_VALUE\n");
            return;
        }

        LARGE_INTEGER addr;
        addr.QuadPart = dat_in_addr;
        // set file pointer to offset of target address within PCIe BAR
        if (INVALID_SET_FILE_POINTER == SetFilePointerEx(h2cx_device, addr, NULL, FILE_BEGIN))
        {
            fprintf(stderr, "Error setting file pointer, win32 error code: %ld\n", GetLastError());
            CloseHandle(h2cx_device);
        }
        else
        {
            DWORD data_size;
            if (!WriteFile(h2cx_device, write_data, bin_data_size, &data_size, NULL))
            {
                fprintf(stderr, "WriteFile to device %s failed with Win32 error code: %d\n", "user_device_path", GetLastError());
                CloseHandle(h2cx_device);
            }
        }
    }

    void map_inputs_llm(HANDLE h2cx_device, struct FPGA_HBM_LN_cfg cfg, uint16_t* data, uint64_t dat_in_addr) {
        int bin_data_size = Tb*cfg.Win*cfg.Hin*cfg.CHin_div_LTout*MAX_DAT_DW*L_Tout/32/group;
        int* write_data[group];
        for (int i=0;i<group;i++) {
            write_data[i] = (int*)malloc(sizeof(int)*bin_data_size);
        }
        DAT_IN_TRANS_FUNCTION_LN_demo(cfg, data, write_data);

        uint64_t HBM_base_address =0;
        for(uint64_t m=0; m<group; m++)
        {
            HBM_base_address = m*(1<<28);
            send_inputs(h2cx_device, (BYTE*)write_data[m], HBM_base_address+dat_in_addr, (DWORD)(bin_data_size*4));
        }
    }
    
    int get_output(HANDLE accel)
    {
        int read_data = CSB_Read(accel, 40);
        // printf("FPGA result: %d\n", next_id);
        return read_data;
    }

    bool init_Socket()
    {
        WSADATA wsadata;
        if (0 != WSAStartup(MAKEWORD(2, 2), &wsadata))
        {
            perror("WSAStartup");
            return false;
        }
        return true;
    }

// #elif defined(__linux__)
#else
    // ************************ linux ************************ //
    typedef void (*Module)(char *, int, int);
    typedef void (*Module_Stream)(char *, int, int);

    double getSystemTimeNs()
    {
        struct timespec ts; // 存储时间的结构体，包含秒和纳秒

        // 获取系统实时时间（CLOCK_REALTIME），精度到纳秒
        // 其他时钟类型：CLOCK_MONOTONIC（单调时间，不受系统时间修改影响）
        if (clock_gettime(CLOCK_REALTIME, &ts) == -1)
        {
            perror("clock_gettime failed");
            return 0;
        }

        // 转换为总纳秒（方便计算时间差）
        // uint64_t total_ns = (uint64_t)ts.tv_sec * TIME_S_TO_NS + ts.tv_nsec;
        double total_ns = ts.tv_sec * (double)TIME_S_TO_NS + ts.tv_nsec;
        return total_ns;
    }

    int send_inputs(char *h2cx_device, uint8_t *write_data, uint64_t dat_in_addr, uint64_t bin_data_size)
    {
        char *infname = "./input_buffer_data/input_buffer.bin";
        FILE *file = fopen(infname, "wb");
        if (file == NULL)
        {
            perror("Error opening file");
            return -1;
        }
        size_t written = fwrite(write_data, sizeof(uint8_t), bin_data_size, file);
        if (written != bin_data_size)
        {
            perror("Error writing to file");
            fclose(file); // 确保在出错时关闭文件
            return -1;
        }
        fclose(file);
        test_dma(h2cx_device, dat_in_addr, 0, bin_data_size, 0, 1, infname, 0);
        remove(infname);
    }

    void map_inputs_llm(char * h2cx_device, struct FPGA_HBM_LN_cfg cfg, uint16_t* data, uint64_t dat_in_addr) {
        int bin_data_size = Tb*cfg.Win*cfg.Hin*cfg.CHin_div_LTout*MAX_DAT_DW*L_Tout/32/group;
        int* write_data[group];
        for (int i=0;i<group;i++)
            write_data[i] = (int*)malloc(sizeof(int)*bin_data_size);
        DAT_IN_TRANS_FUNCTION_LN_demo(cfg, data, write_data);

        uint64_t HBM_base_address =0;
        for(uint64_t m=0;m<group;m++)
        {
            HBM_base_address = m*(1<<28);
            // send_inputs(h2cx_device, (uint8_t*)write_data[m], HBM_base_address+dat_in_addr, (uint64_t)(bin_data_size*4));
            WriteFile_linux(h2cx_device, (uint8_t*)write_data[m], HBM_base_address+dat_in_addr, (uint64_t)(bin_data_size*4));
        }
    }

    uint32_t get_output(char *accel) {
        int read_data = CSB_Read(accel, 40); 
        // uint32_t next_id = (uint32_t)read_data;
        // printf("FPGA result: %d\n", next_id);
        return (uint32_t)read_data;
    }

#endif

// Read one bank and unpack its interleaved FP16 lanes into
// [channel_block][token][channel_in_bank] order.
static int read_logits_from_HBM_bank(
    struct FPGA_HBM_MVM_BN_cfg cfg,
    FPGA_HBM_DEVICE_HANDLE c2hx_device,
    int bank,
    size_t words_per_bank_row,
    size_t halfs_per_bank_row,
    size_t words_per_row_per_bank,
    size_t bytes_per_bank,
    half *bank_logits)
{
    // Wout 是本次需要读回的 token 数；每个 token 的词表通道按 L_Tout 分块。
    const int token_count = cfg.Wout;
    // 每个 HBM bank 都保存所有通道块的本 bank 部分，每块中又包含所有 token。
    const size_t rows_per_bank = (size_t)token_count * cfg.CHout_div_LTout;
    uint8_t *read_data = allocate_buffer((uint32_t)bytes_per_bank, 0);
    if (read_data == NULL)
    {
        fprintf(stderr, "Failed to allocate %zu bytes for HBM bank %d logits\n",
                bytes_per_bank, bank);
        return -1;
    }

    // bank 是并行 HBM 通道之一（本平台 group == HBM_Port == 32）。
    // 各 bank 使用相同的 bank 内偏移；主机地址需加 bank * 256 MiB 选中具体 bank。
    const uint64_t bank_base_address = (uint64_t)bank * (1ULL << 28);
#if defined(_WIN32) || defined(_WIN64)
    // Windows XDMA 读接口：从指定 bank 的 logits 起始偏移读取该 bank 的完整数据。
    c2hx_device_read(c2hx_device, bank_base_address + cfg.DAT_OUT_BASE_ADDR,
                     (DWORD)bytes_per_bank, read_data);
#else
    // Linux 读接口，并确认实际读到的字节数等于请求长度。
    const int read_size = ReadFile_linux(c2hx_device, read_data,
                                         bank_base_address + cfg.DAT_OUT_BASE_ADDR,
                                         bytes_per_bank);
    if (read_size != (int)bytes_per_bank)
    {
        fprintf(stderr, "Failed to read HBM bank %d: %d of %zu bytes\n",
                bank, read_size, bytes_per_bank);
        free(read_data);
        return -1;
    }
#endif

    // 硬件输出按 [通道块][token] 排行；每个 32 位字打包两个 FP16 logits。
    const int *packed_rows = (const int *)read_data;
    for (size_t row = 0; row < rows_per_bank; row++)
    {
        for (size_t word = 0; word < words_per_bank_row; word++)
        {
            // word 的低 16 位和高 16 位分别是连续的两个 FP16 值。
            const int packed = packed_rows[row * words_per_row_per_bank + word];
            uint16_t value_bits[2] = {
                (uint16_t)packed,
                (uint16_t)((uint32_t)packed >> 16)
            };
            // 解包后仍按 [通道块][token][bank 内 lane] 顺序紧密存放。
            const size_t output_offset = row * halfs_per_bank_row + word * 2;
            uint16_to_half(value_bits, 2, bank_logits + output_offset);
        }
    }

#if defined(_WIN32) || defined(_WIN64)
    _aligned_free(read_data);
#else
    free(read_data);
#endif
    return 0;
}

// Merge one bank's logits into the per-token maxima, converting each bank-local
// lane position back into its global vocabulary ID.
static void update_argmax_from_HBM_bank(
    struct FPGA_HBM_MVM_BN_cfg cfg,
    int bank,
    size_t halfs_per_bank_row,
    const half *bank_logits,
    half *max_values,
    uint8_t *has_values,
    int *max_ids)
{
    // 每个 token 独立维护一个最大 logit 和对应的全局词表 token ID。
    const int token_count = cfg.Wout;
    const int vocab_size = cfg.Width_out;

    // 硬件内存行先按词表通道分块，再在每块内按 token 排列。
    for (int channel_block = 0; channel_block < cfg.CHout_div_LTout; channel_block++)
    {
        for (int token = 0; token < token_count; token++)
        {
            // 当前 (channel_block, token) 在 bank_logits 中的起始位置。
            const size_t row_offset =
                ((size_t)channel_block * token_count + token) * halfs_per_bank_row;
            for (size_t lane = 0; lane < halfs_per_bank_row; lane++)
            {
                // L_Tout 个通道分布在 group 个 bank 上：
                // 每个 bank 负责 halfs_per_bank_row 个连续 lane。
                // bank 内 lane 映射回完整词表中的通道号。
                const int channel = channel_block * L_Tout
                    + bank * (int)halfs_per_bank_row + (int)lane;
                // 最后一个 L_Tout 块可能有 padding，不能把 padding 当成有效词表 token。
                if (channel >= vocab_size)
                    continue;

                const half value = bank_logits[row_offset + lane];
                // 第一次遇到有效值时初始化；之后只保留更大的 logit 及其 token ID。
                if (!has_values[token] || value > max_values[token])
                {
                    max_values[token] = value;
                    max_ids[token] = channel;
                    has_values[token] = 1;
                }
            }
        }
    }
}

// Read batched logits bank-by-bank, then compute an independent argmax per token.
int get_tokens_by_HBM_mvmbn_logits(struct FPGA_HBM_MVM_BN_cfg cfg, FPGA_HBM_DEVICE_HANDLE c2hx_device, int *max_ids, int token_capacity)
{
    // 这里的 Wout 是并行处理的 token 数，Width_out 是词表大小。
    const int token_count = cfg.Wout;
    const int vocab_size = cfg.Width_out;
    // 一个 HBM AXI beat 有 256 bit；按 32 bit 整数看是 8 个 word，
    // 每个 word 含两个 FP16，因此每个 bank 的一行有 16 个 logits。
    const size_t words_per_bank_row = HBM_AXI_DATA_WIDTH / 32;
    const size_t halfs_per_bank_row = words_per_bank_row * 2;
    // 输出的一行在 group 个 bank 间交错分布；本 bank 保存整行的 1/group。
    const size_t words_per_row_per_bank = MAX_DAT_DW * L_Tout / 32 / group;

    // 检查调用方缓冲区、batch 形状和配置布局，避免按错误尺寸读 HBM。
    if (max_ids == NULL || token_count <= 0 || token_count > MAX_TOKEN_COUNT ||
        token_count > token_capacity || cfg.Hout != 1 || vocab_size <= 0 ||
        // 词表输出应正好按 L_Tout 向上取整得到通道块数。
        cfg.CHout_div_LTout != (vocab_size - 1) / L_Tout + 1 ||
        // 硬件每 bank 每行应为一个 AXI beat；所有 bank 的 lane 合起来应是 L_Tout。
        words_per_row_per_bank != words_per_bank_row ||
        halfs_per_bank_row * group != (size_t)L_Tout)
    {
        fprintf(stderr, "Invalid multi-token logits readback configuration\n");
        return -1;
    }

    // 每个 token 都有全部词表通道块；这些 (通道块, token) 行分别存在每个 bank。
    const size_t rows_per_bank = (size_t)token_count * cfg.CHout_div_LTout;
    // 每行在一个 bank 中占用 words_per_row_per_bank 个 32-bit 字。
    const size_t words_per_bank = rows_per_bank * words_per_row_per_bank;
    // XDMA 以字节数为读长度；sizeof(int) 将 32-bit word 数转换成字节数。
    const size_t bytes_per_bank = words_per_bank * sizeof(int);
    // XDMA 接口的长度参数最多为 32 bit，提前拒绝超过它能表示的读请求。
    if (bytes_per_bank > 0xffffffffu)
    {
        fprintf(stderr, "Multi-token logits readback size exceeds XDMA limit\n");
        return -1;
    }

    // 只缓存一个 bank 解包后的 logits，再逐 bank 更新最大值；
    // 不需要同时保存 token_count * vocab_size 的完整矩阵。
    const size_t bank_logit_count = rows_per_bank * halfs_per_bank_row;
    half *bank_logits = (half *)malloc(sizeof(half) * bank_logit_count);
    // 每个 token 一份当前最大值和“是否已遇到有效通道”的标志。
    half *max_values = (half *)malloc(sizeof(half) * token_count);
    uint8_t *has_values = (uint8_t *)calloc(token_count, sizeof(uint8_t));
    if (bank_logits == NULL || max_values == NULL || has_values == NULL)
    {
        fprintf(stderr, "Failed to allocate CPU Argmax state for %d tokens\n", token_count);
        free(bank_logits);
        free(max_values);
        free(has_values);
        return -1;
    }
    // 清零输出，后续由各 bank 的有效通道逐步更新。
    memset(max_ids, 0, sizeof(int) * token_count);

    const double start_time = getSystemTimeNs();
    // 所有 HBM bank 共同组成完整词表；逐个读取并合并各 bank 的局部 logits。
    for (int bank = 0; bank < group; bank++)
    {
        // 第一步：读取当前 bank，并把打包的 FP16 数据解包到 bank_logits。
        if (read_logits_from_HBM_bank(cfg, c2hx_device, bank,
                                      words_per_bank_row, halfs_per_bank_row,
                                      words_per_row_per_bank, bytes_per_bank,
                                      bank_logits) != 0)
        {
            free(bank_logits);
            free(max_values);
            free(has_values);
            return -1;
        }

        // 第二步：将当前 bank 的局部 lane 映射成词表 ID，并更新每个 token 的全局最大值。
        update_argmax_from_HBM_bank(cfg, bank, halfs_per_bank_row,
                                    bank_logits, max_values, has_values, max_ids);
    }

    // 每个 token 至少应在全部 bank 中读到一个真实词表通道。
    for (int token = 0; token < token_count; token++)
    {
        if (!has_values[token])
        {
            fprintf(stderr, "No logits were read for token %d\n", token);
            free(bank_logits);
            free(max_values);
            free(has_values);
            return -1;
        }
    }

    // 返回处理 token 的数量；调用方据此区分成功和 -1 错误。
    const double end_time = getSystemTimeNs();
    const double time_read_hbm = (end_time - start_time) * 1000.0 / (double)TIME_S_TO_NS;
    printf("get_tokens_by_HBM_mvmbn_logits tokens=%d time_read_hbm=%.3fms\n", token_count, time_read_hbm);
    free(bank_logits);
    free(max_values);
    free(has_values);
    return token_count;
}

int get_token_by_HBM_mvmbn_logits(struct FPGA_HBM_MVM_BN_cfg cfg, FPGA_HBM_DEVICE_HANDLE c2hx_device)
{
    int max_id = -1;
    if (get_tokens_by_HBM_mvmbn_logits(cfg, c2hx_device, &max_id, 1) != 1)
        return -1;
    return max_id;
}

class RPCClient
{
    typedef uint16_t (*exe_t)(RPCClient *, std::string);
    typedef uint16_t (*exe_bytes_t)(RPCClient *, uint8_t *data, int size);

public:
    static Module llm_mod;
    static Module_Stream llm_mod_stream;
#if defined(_WIN32) || defined(_WIN64)
    RPCClient(int client, HANDLE accel, HANDLE c2hx, HANDLE h2cx, uint64_t llm_data_in_addr, uint64_t llm_data_out_addr) {
        this->client = client;
        this->accel = accel;
        this->c2hx = c2hx;
        this->h2cx = h2cx;
#else
    RPCClient(int client, char *accel, char *c2hx, char *h2cx, uint64_t llm_data_in_addr, uint64_t llm_data_out_addr) {
        this->client = client;
        memset(this->accel, 0 , sizeof(this->accel));
        memset(this->c2hx, 0 , sizeof(this->c2hx));
        memset(this->h2cx, 0 , sizeof(this->h2cx));
        strncpy(this->accel, accel, sizeof(this->accel) - 1);
        strncpy(this->c2hx, c2hx, sizeof(this->c2hx) - 1);
        strncpy(this->h2cx, h2cx, sizeof(this->h2cx) - 1);
#endif

        this->llm_data_in_addr = llm_data_in_addr;
        this->llm_data_out_addr = llm_data_out_addr;
        this->last_token = 0;
        bytes_command["vllm"] = run_model_vllm_show;
        bytes_command["rkvs"] = run_model_vllm_show;
        command["time"] = run_model_kvcache_time_show;
        r_buffer = (char *)malloc(r_buffer_size);
        s_buffer = (char *)malloc(s_buffer_size);
        s_bytes_buffer = (char *)malloc(s_bytes_buffer_size);
        memset(r_buffer, 0, r_buffer_size);
        memset(s_buffer, 0, s_buffer_size);
        memset(s_bytes_buffer, 0, s_bytes_buffer_size);
    }

    ~RPCClient()
    {
        free(r_buffer);
        free(s_buffer);
        free(s_bytes_buffer);
    }

    void wrap_recv()
    {
        memset(r_buffer, 0, r_buffer_size);
        r_size = recv(client, r_buffer, r_buffer_size, 0);
        // printf("recv size %d\n", r_size);
        if (r_size <= 0)
        {
            perror("receive");
            exit(-1);
        }
    }

    void wrap_send()
    {
        if (send(client, s_buffer, s_buffer_size, 0) <= 0)
        {
            perror("send");
            exit(-1);
        }
        memset(s_buffer, 0, s_buffer_size);
    }

    void wrap_bytes_send(int send_size)
    {
        // printf("wrap_bytes_send, size %d\n", send_size);
        int total_sent = 0;
        while (total_sent < send_size)
        {
            const int sent = send(client, s_bytes_buffer + total_sent,
                                  send_size - total_sent, 0);
            if (sent <= 0)
            {
                perror("send");
                exit(-1);
            }
            total_sent += sent;
        }
        memset(s_bytes_buffer, 0, s_bytes_buffer_size);
    }

    int main_loop()
    {
        wrap_recv();
        printf("hello\n");
        char *message = r_buffer;
        std::string token_str;
        token_str.assign(message, 7);
        printf("main_loop, receive message=%s\n", message);//commandrkvsattrs0086
        if (isEqual("command", message))
        {
            message += strlen("command");
            std::string name;
            std::string attrs;
            name.assign(message, 4);
            std::cout << name << std::endl;
            message += 4;
            if (isEqual("attrs", message))
            {
                message += 5;
                int size = atoi(std::string().assign(message, UINT32_BYTE_SIZE).c_str());
                message += UINT32_BYTE_SIZE;
                attrs.assign(message, size);
                message += size;
                printf("main_loop, command size=%d\n", size);//rkvs
            }
            else
            {
                attrs = "";
            }
            exe_t func;
            exe_bytes_t bytes_func;
            if ((bytes_func = bytes_command[name]) != nullptr)
            {
                int head_size = 20;//strlen("command") + 4 + strlen("attrs") + UINT32_BYTE_SIZE;
                int data_size = r_size - head_size;
                uint16_t ret_state = bytes_func(this, (uint8_t *)r_buffer + head_size, data_size);
            }
            else if ((func = command[name]) != nullptr)
            {
                uint16_t ret_state = func(this, attrs);
                memcpy(s_buffer, &ret_state, sizeof(uint16_t));
                std::cout << "response:" << ret_state << std::endl;
                wrap_send();
            }
            else
            {
                uint16_t ret_state = -1;
                memcpy(s_buffer, &ret_state, sizeof(uint16_t));
                sprintf(s_buffer + sizeof(uint16_t), "not found command function, please retry!");
                wrap_send();
            }
        }
        else
        {
            if (isEqual("quit", message))
            {
                return 0;
            }
            uint16_t ret_state = -2;
            memcpy(s_buffer, &ret_state, sizeof(uint16_t));
            sprintf(s_buffer + sizeof(uint16_t), "not rpc command, please retry!");
            wrap_send();
        }
        return 1;
    }

    static uint16_t run_model_vllm_show(RPCClient *client, uint8_t *input, int size)
    {
        uint8_t *ptr = input;

        uint32_t one_token = 1;
        uint16_t token_len = *((uint16_t *)ptr);
        ptr += 2;
        uint16_t kvcache = *((uint16_t *)ptr);
        ptr += 2;
        uint16_t memory = *((uint16_t *)ptr);
        ptr += 2;
        uint32_t *input_ids = (uint32_t *)(ptr);

        uint16_t *llm_input = NULL;
        printf("token_len %d\n", token_len);
        if (token_len <= 0)
        {
            printf("token len error\n");
            return -1;
        }

        int index = 0;
        uint16_t token_q = token_len;
        uint32_t ids[MAX_TOKEN_COUNT];
        // token_len = 17;//22;//for test
        int llm_input_size = token_len * EMBEDDINGS_DIMENSION * sizeof(uint16_t);
        llm_input = (uint16_t *)malloc(llm_input_size);
        for (int i = 0; i < token_len; i++)
        {
            // printf("input token-%d is %d\n", i, input_ids[i]);
            set_inputs(llm_input, input_ids[i], i);
        }

        // printf("read LN0_input.bin before\n");
        // read_bin_file("/userdata/demo/FPGA_Demo_QWen3/test_data/LN0_input.bin", (uint8_t*)llm_input);
        // printf("read LN0_input.bin end\n");

        struct FPGA_HBM_LN_cfg cfg_ln = GetFPGA_HBM_LN_cfg(
            /*Height*/ token_len, /*Hin*/ 1, /*Width_in*/ EMBEDDINGS_DIMENSION,
            /*DAT_IN_BASE_ADDR*/ client->llm_data_in_addr,
            /*LN_WT_BASE_ADDR*/ UINT64_C(0),  // 0x000000000,//hbm0,
            /*DAT_OUT_BASE_ADDR*/ UINT64_C(0) // 0x007f2b3c0//runtime1
        );
        map_inputs_llm(client->h2cx, cfg_ln, llm_input, client->llm_data_in_addr);
        free(llm_input);
        llm_input = NULL;
        token_len += client->last_token;
        printf("cur token %d, last token %d\n", token_len, client->last_token);

        double startTime0 = getSystemTimeNs();
        llm_mod(client->accel, token_len, client->last_token);
        double endTime0 = getSystemTimeNs();
        double time_prefill = (endTime0 - startTime0) / (double)TIME_S_TO_NS;
        double speed_prefill = 0.0;
        if(time_prefill > 0){
            speed_prefill = token_len / time_prefill; // tokens/秒
        }
        printf("qwen3_prefill token=%d, time_prefill=%.2fs, speed=%.2f tokens/s, endTime0=%.2f\n", token_len, time_prefill, speed_prefill, endTime0);

        const int hardware_index = get_output(client->accel);
        struct FPGA_HBM_MVM_BN_cfg cfg_mvmbn_argmax = GetFPGA_HBM_MVM_BN_cfg(
            /*Height*/ token_len, /*Hin*/ 1, /*Width_in*/ 4096, /*Width_out*/ 151936,
            /*DAT_IN_BASE_ADDR*/ runtime1, /*HBM00_WT_BASE_ADDR*/ hbm651,
            /*BN_BASE_ADDR*/ hbm652, /*DAT_OUT_BASE_ADDR*/ runtime2
        );
        int *prefill_token_ids = (int *)malloc(sizeof(int) * token_len);
        if (prefill_token_ids == NULL)
        {
            fprintf(stderr, "Failed to allocate prefill Argmax results for %d tokens\n", token_len);
            client->last_token = 0;
            return -1;
        }
        const int read_token_count = get_tokens_by_HBM_mvmbn_logits(
            cfg_mvmbn_argmax, client->c2hx, prefill_token_ids, token_len);
        if (read_token_count != token_len)
        {
            fprintf(stderr, "Prefill logits readback failed: expected %d rows, got %d\n",
                    token_len, read_token_count);
            free(prefill_token_ids);
            client->last_token = 0;
            return -1;
        }

        // Prefill predicts from the final prompt row; the batched hardware CSR value
        // is not a substitute for selecting that row's logits explicitly.
        index = prefill_token_ids[token_len - 1];
        printf("Prefill hardware index=%d, final-row logits index=%d, token_len=%d\n",
               hardware_index, index, token_len);
        if (hardware_index != index)
        {
            for (int i = 0; i < token_len; i++)
            {
                if (prefill_token_ids[i] == hardware_index)
                {
                    printf("Prefill hardware index matches logits row[%d]\n", i);
                    break;
                }
            }
        }
        free(prefill_token_ids);

        ids[token_len] = index;

        uint8_t *send_ptr = (uint8_t *)client->s_bytes_buffer;
        memcpy(send_ptr, &one_token, UINT32_BYTE_SIZE);
        memcpy(send_ptr + 4, &index, UINT32_BYTE_SIZE);
        send_ptr += 2 * UINT32_BYTE_SIZE;
        int send_size = send_ptr - (uint8_t *)client->s_bytes_buffer;

        client->wrap_bytes_send(send_size);

        double time_total = 0;
        uint16_t time_count = 0;
        int mtp_count = 3;
        //提问“你好”，对应的整个推理过程的tokens
        const int mtp_reference_tokens[] = {
            151644, 872, 271, 108386, 151645, 198, 151644, 77091, 198, 151667,
            271, 151668, 271, 108386, 6313, 112169, 104639, 56568, 1773, 104198, 31935,
            64559, 99320, 56007, 3837, 46944, 101951, 102064, 104949, 3837, 35946,
            104067, 102422, 101077, 100364, 56568, 106185, 86119, 5373, 71817, 105051,
            3837, 100631, 100009, 100836, 100281, 1773, 104139, 109944, 99663, 26939,
            103929, 101037, 11319, 144236, 151645
        };
        const size_t mtp_reference_token_count =
            sizeof(mtp_reference_tokens) / sizeof(mtp_reference_tokens[0]);
        while (index != 151645 && token_len < MAX_TOKEN_COUNT)
        {
            if(token_len == 2047){
                printf("run_model_vllm_show token len is too large， now is 2047\n");
            }
            const size_t available_reference_tokens =
                (size_t)token_len < mtp_reference_token_count
                    ? mtp_reference_token_count - (size_t)token_len
                    : 0;
            const int current_mtp_count = available_reference_tokens == 0
                ? 1
                : (available_reference_tokens < (size_t)mtp_count
                    ? (int)available_reference_tokens
                    : mtp_count);

            const size_t mtp_input_bytes =
                (size_t)current_mtp_count * EMBEDDINGS_DIMENSION * sizeof(uint16_t);
            uint16_t *mtp_input = (uint16_t *)allocate_buffer((uint32_t)mtp_input_bytes, 0);
            if (mtp_input == NULL)
            {
                fprintf(stderr, "Failed to allocate %zu bytes for MTP input\n", mtp_input_bytes);
                client->last_token = 0;
                return -1;
            }

            if (available_reference_tokens == 0)
            {
                printf("\nMTP reference exhausted at token_len=%d; using current index=%d\n",
                       token_len, index);
                set_inputs(mtp_input, index, 0);
            }
            else
            {
                printf("\nMTP simulated start ........... token[%d]=%d ...........\n",
                       token_len, mtp_reference_tokens[token_len]);
                for (int i = 0; i < current_mtp_count; i++)
                {
                    const int draft_token = mtp_reference_tokens[token_len + i];
                    printf("MTP simulated draft token[%d]=%d\n", token_len + i, draft_token);
                    set_inputs(mtp_input, draft_token, i);
                }
            }

            struct FPGA_HBM_LN_cfg cfg_ln_mtp = GetFPGA_HBM_LN_cfg(
                /*Height*/ current_mtp_count, /*Hin*/ 1, /*Width_in*/ EMBEDDINGS_DIMENSION,
                /*DAT_IN_BASE_ADDR*/ client->llm_data_in_addr,
                /*LN_WT_BASE_ADDR*/ UINT64_C(0),
                /*DAT_OUT_BASE_ADDR*/ UINT64_C(0)
            );
            map_inputs_llm(client->h2cx, cfg_ln_mtp, mtp_input, client->llm_data_in_addr);
#if defined(_WIN32) || defined(_WIN64)
            _aligned_free(mtp_input);
#else
            free(mtp_input);
#endif

            client->last_token = token_len;
            token_len++;

            double startTime = getSystemTimeNs();
            llm_mod(client->accel, current_mtp_count, client->last_token);
            double endTime = getSystemTimeNs();
            int predict_index = get_output(client->accel);
            double time_latency_argmax = (endTime - startTime) * 1000.0 / (double)TIME_S_TO_NS; // 毫秒
            time_total += endTime - startTime;
            time_count++;

            startTime = getSystemTimeNs();
            struct FPGA_HBM_MVM_BN_cfg cfg_mvmbn_argmax_mtp = GetFPGA_HBM_MVM_BN_cfg(
                /*Height*/ current_mtp_count, /*Hin*/ 1, /*Width_in*/ 4096, /*Width_out*/ 151936,
                /*DAT_IN_BASE_ADDR*/ runtime1, /*HBM00_WT_BASE_ADDR*/ hbm651,
                /*BN_BASE_ADDR*/ hbm652, /*DAT_OUT_BASE_ADDR*/ runtime2
            );
            int *mtp_token_ids = (int *)malloc(sizeof(int) * current_mtp_count);
            if (mtp_token_ids == NULL)
            {
                fprintf(stderr, "Failed to allocate MTP Argmax results\n");
                client->last_token = 0;
                return -1;
            }
            const int read_token_count = get_tokens_by_HBM_mvmbn_logits(
                cfg_mvmbn_argmax_mtp, client->c2hx, mtp_token_ids, current_mtp_count);
            endTime = getSystemTimeNs();
            double time_latency_logits = (endTime - startTime) * 1000.0 / (double)TIME_S_TO_NS; // 毫秒

            if (read_token_count != current_mtp_count)
            {
                fprintf(stderr, "MTP logits readback failed: expected %d rows, got %d\n",
                        current_mtp_count, read_token_count);
                free(mtp_token_ids);
                client->last_token = 0;
                return -1;
            }

            for (int i = 0; i < read_token_count; i++)
                printf("MTP validation logits argmax token[%d]=%d\n", i, mtp_token_ids[i]);
            index = mtp_token_ids[0];
            printf("MTP selected index=%d, predict_index=%d, token_len=%d, time_latency_argmax=%.2fms, time_latency_logits=%.2fms\n\n",
                   index, predict_index, token_len, time_latency_argmax, time_latency_logits);
            free(mtp_token_ids);
            #ifdef PRINT_STEP
                printf("Get index=%d, token_len=%d\n", index, token_len);
            #endif

            if (index < EMBEDDINGS_TOKEN_LEN)
            {
                uint8_t *send_ptr = (uint8_t *)client->s_bytes_buffer;
                memcpy(send_ptr, &one_token, UINT32_BYTE_SIZE);
                memcpy(send_ptr + UINT32_BYTE_SIZE, &index, UINT32_BYTE_SIZE);
                send_ptr += 2 * UINT32_BYTE_SIZE;
                int send_size = send_ptr - (uint8_t *)client->s_bytes_buffer;
                // printf("Send to client. token_len=%d, index=%d, send_size=%d\n", token_len, index, send_size);
                client->wrap_bytes_send(send_size);
            }
            else
            {
                printf("!!!!!!!!!!!!!!! client accel read failed index %d\n", index);
            }
        }
        client->last_token = 0;

        int token_num = token_len + 1 - token_q;
        double first_token_latency = (endTime0 - startTime0) * 1000.0 / (double)TIME_S_TO_NS; // 毫秒
        double speed = 0.0;
        if(time_total > 0){
            speed = time_count * (double)TIME_S_TO_NS / time_total;                  // token/秒
        }
        printf("run_model end index=%d, token_num=%d, time_total=%.2f, first_token_latency=%.2fms, speed=%.2ftoken/s\n", index, token_num, time_total, first_token_latency, speed);
        // client->bandwidth = (client->speed)*3.88;

        return 0;
    }

    static uint16_t run_model_vllm_show_2(RPCClient *client, uint8_t *input, char *(*tokenizer)(const uint32_t *, uint32_t), char *answer, int *len_a, int *len_t)
    {
        uint8_t *ptr = input + 20;
        uint32_t one_token = 1;
        uint16_t token_len = *((uint16_t *)ptr);
        ptr += 2;
        uint16_t kvcache = *((uint16_t *)ptr);
        ptr += 2;
        uint16_t memory = *((uint16_t *)ptr);
        ptr += 2;
        uint32_t *input_ids = (uint32_t *)(ptr);

        uint16_t *llm_input = NULL;
        printf("token_len %d\n", token_len);
        if (token_len <= 0)
        {
            printf("token len error\n");
            return -1;
        }

        uint32_t ids[MAX_TOKEN_COUNT] = {0};
        uint16_t token_q = token_len;
        int llm_input_size = token_len * EMBEDDINGS_DIMENSION * sizeof(uint16_t);
        llm_input = (uint16_t *)malloc(llm_input_size);
        for (int i = 0; i < token_len; i++)
        {
            // printf("input token-%d is %d\n", i, input_ids[i]);
            set_inputs(llm_input, input_ids[i], i);
        }

        struct FPGA_HBM_LN_cfg cfg_ln = GetFPGA_HBM_LN_cfg(
            /*Height*/ token_len, /*Hin*/ 1, /*Width_in*/ EMBEDDINGS_DIMENSION,
            /*DAT_IN_BASE_ADDR*/ client->llm_data_in_addr,
            /*LN_WT_BASE_ADDR*/ NULL,  // 0x000000000,//hbm0,
            /*DAT_OUT_BASE_ADDR*/ NULL // 0x007f2b3c0//runtime1
        );
        struct FPGA_HBM_LN_cfg cfg_ln_kvcache = GetFPGA_HBM_LN_cfg(
            /*Height*/ 1, /*Hin*/ 1, /*Width_in*/ EMBEDDINGS_DIMENSION,
            /*DAT_IN_BASE_ADDR*/ client->llm_data_in_addr,
            /*LN_WT_BASE_ADDR*/ NULL,  // 0x000000000,
            /*DAT_OUT_BASE_ADDR*/ NULL // 0x007f2b3c0//runtime1
        );
        map_inputs_llm(client->h2cx, cfg_ln, llm_input, client->llm_data_in_addr);
        free(llm_input);
        llm_input = NULL;
        token_len += client->last_token;
        printf("cur token %d, last token %d\n", token_len, client->last_token);

        double startTime0 = getSystemTimeNs();
        llm_mod_stream(client->accel, token_len, client->last_token);
        double endTime0 = getSystemTimeNs();
        double time_prefill = (endTime0 - startTime0) / (double)TIME_S_TO_NS;
        double speed_prefill = token_len / time_prefill; // tokens/秒
        printf("qwen3_prefill token=%d, time_prefill=%.2f s, speed=%.2f tokens/s\n", token_len, time_prefill, speed_prefill);

        int offset = 0;
        uint32_t token_id_index = 0;
        uint32_t lastTokenId = get_output(client->accel);
        ids[token_id_index] = lastTokenId;
        char *decodeToken = tokenizer(&(ids[token_id_index]), 1);
        printf("Get token_id=%d, id_index=%d, token_len=%d, decodeToken=%s\n", lastTokenId, token_id_index, token_len, decodeToken);
        fflush(stdout);
        uint16_t len_token = strlen(decodeToken);
        memcpy(answer + offset, decodeToken, len_token);
        offset += len_token;
        *len_a = offset;
        free(decodeToken);

        uint32_t bin_data_size = EMBEDDINGS_DIMENSION * 2;
        uint8_t *kvcache_data = allocate_buffer(bin_data_size, 0);
        double time_total = 0;
        uint16_t idsCacheUsedCount = 0;
        bool isUtf8String = false;
        while (lastTokenId != 151645 && token_len < MAX_TOKEN_COUNT)
        {
            if(token_len == 2047){
                printf("run_model_vllm_show token len is too large， now is 2047\n");
            }

            set_inputs((uint16_t *)kvcache_data, lastTokenId, 0);
            map_inputs_llm(client->h2cx, cfg_ln_kvcache, (uint16_t *)kvcache_data, client->llm_data_in_addr);
            client->last_token = token_len;
            token_len++;
            token_id_index++;

            double startTime = getSystemTimeNs();
            llm_mod_stream(client->accel, 1, client->last_token);
            double endTime = getSystemTimeNs();
            time_total += endTime - startTime;

            lastTokenId = get_output(client->accel);
            ids[token_id_index] = lastTokenId;
            decodeToken = tokenizer(&(ids[token_id_index]), 1);
            isUtf8String = check_utf8_string(decodeToken);
            if (!isUtf8String)
            {
                idsCacheUsedCount++;
                printf("Get token_id=%d, id_index=%d, token_len=%d, is not utf-8 str, CacheCount=%d\n", lastTokenId, token_id_index, token_len, idsCacheUsedCount);
            }
            printf("Get token_id=%d, id_index=%d, token_len=%d, decodeToken=%s, isUtf8String=%d\n", lastTokenId, token_id_index, token_len, decodeToken, isUtf8String);
            if (isUtf8String || 151645 == lastTokenId || token_len >= MAX_TOKEN_COUNT)
            {
                decodeToken = tokenizer(&(ids[token_id_index - idsCacheUsedCount]), idsCacheUsedCount + 1);
                len_token = strlen(decodeToken);
                memcpy(answer + offset, decodeToken, len_token);
                offset += len_token;
                *len_a = offset;
                printf("Get token_id=%d, id_index=%d, token_len=%d, decodeToken=%s\n", lastTokenId, token_id_index, token_len, decodeToken);
                free(decodeToken);
                idsCacheUsedCount = 0;
            }

            fflush(stdout);
            *len_t = (*len_t) + 1;
        }
        free(kvcache_data);
        kvcache_data = NULL;
        if (memory)
        {
            client->last_token = token_len + 1;
        }
        else
        {
            client->last_token = 0;
        }

        int token_num = token_len + 1 - token_q;
        double first_token_latency = (endTime0 - startTime0) * 1000.0 / TIME_S_TO_NS; // 毫秒
        double speed = token_id_index * (double)TIME_S_TO_NS / time_total;              // token/秒
        printf("run_model end token_id_index=%d, token_num=%d, time_total=%.2f, first_token_latency=%.2f ms, speed=%.2f token/s\n", token_id_index, token_num, time_total, first_token_latency, speed);
        // client->bandwidth = (client->speed)*3.88;

        return 0;
    }

    static uint16_t run_model_kvcache_time_show(RPCClient *client, std::string attrs)
    {
        memcpy(client->s_buffer + 0, &client->latency, sizeof(float));
        memcpy(client->s_buffer + 4, &client->speed, sizeof(float));
        memcpy(client->s_buffer + 8, &client->bandwidth, sizeof(float));
        client->wrap_send();
        return 0;
    }

private:
    bool isEqual(const std::string &target, char *source)
    {
        for (int i = 0; i < target.size(); i++)
        {
            if (target[i] != source[i])
            {
                return false;
            }
        }
        return true;
    }
    char *r_buffer;
    char *s_buffer;
    char *s_bytes_buffer;
    int r_buffer_size = 100 * 1024 * 1024;
    int s_buffer_size = 4096;
    int s_bytes_buffer_size = 100 * 1024 * 1024;
    int r_size;
    int client;
#if defined(_WIN32) || defined(_WIN64)
    HANDLE accel;
    HANDLE c2hx;
    HANDLE h2cx;
#else
    char accel[256];
    char c2hx[256];
    char h2cx[256];
#endif
    uint64_t llm_data_in_addr;
    uint64_t llm_data_out_addr;
    uint64_t image_in_addr;
    uint64_t conv_pos_embed_in_addr;
    uint64_t resampler_ln_q_in_addr;
    uint64_t resampler_q_pos_embed_in_addr;
    uint64_t resampler_k_pos_embed_in_addr;
    uint64_t vit_output_addr;
    int last_token;
    float latency;
    float speed;
    float bandwidth;
    std::map<std::string, exe_t> command;
    std::map<std::string, exe_bytes_t> bytes_command;
};

// 定义 static 成员（必须在全局作用域）
Module_Stream RPCClient::llm_mod = qwen3_test;
Module_Stream RPCClient::llm_mod_stream = qwen3_test;

#endif // SERVER_LAST_TOKEN_2048_QWEN_H
