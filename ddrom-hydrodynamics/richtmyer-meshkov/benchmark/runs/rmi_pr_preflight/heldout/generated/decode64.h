/* Mixed-precision stage solver for the frozen 4×4 rank-68 projections. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../../../rmi_dg_eqp3/flux_v1.h"
static const float extra_test[]={-0x1.0290680000000p-2f,0x1.0043760000000p+1f,-0x1.5779c20000000p+2f,0x1.730f940000000p-2f,0x1.fbcdb40000000p-3f,0x1.2d2b260000000p+2f,-0x1.cf885a0000000p+1f,0x1.094dee0000000p+2f,-0x1.20af7e0000000p+0f,-0x1.b79e5a0000000p+0f,-0x1.fbc0bc0000000p+1f,0x1.5158060000000p+0f,0x1.4208fe0000000p+2f,0x1.b096b00000000p+1f,0x1.d586be0000000p-3f,0x1.73b9f40000000p-2f,-0x1.d0c3fc0000000p-2f,-0x1.d19a3e0000000p+1f,-0x1.67cbf80000000p-2f,0x1.a35a980000000p-1f,-0x1.88944c0000000p+1f,-0x1.e3426a0000000p+1f,0x1.a3bc220000000p+3f,-0x1.ab9ffc0000000p-2f,0x1.bff2980000000p-2f,-0x1.fa4ca00000000p+2f,0x1.473ab40000000p+2f,-0x1.168d3c0000000p+3f,-0x1.7bf5360000000p-2f,0x1.1201440000000p+2f,0x1.39757a0000000p+3f,0x1.345a2c0000000p+0f,-0x1.dbc7040000000p+3f,-0x1.0ea87c0000000p+2f,-0x1.df0cda0000000p+0f,-0x1.626dd40000000p+0f,-0x1.0d27c40000000p-3f,0x1.38ec680000000p+3f,-0x1.f798860000000p+0f,-0x1.9948ac0000000p+0f,0x1.7862d20000000p+2f,0x1.628f200000000p+0f,-0x1.a8da840000000p+2f,0x1.33d34e0000000p-2f,-0x1.3fcae20000000p+0f,0x1.1ad3b20000000p+2f,0x1.0c769a0000000p+0f,-0x1.7aca020000000p+2f,0x1.1f06a60000000p+1f,-0x1.036a520000000p+2f,-0x1.23bc920000000p+3f,-0x1.a789bc0000000p+2f,0x1.a18f0c0000000p+4f,0x1.83c8680000000p-3f,0x1.53bdb60000000p+1f,0x1.6836620000000p+0f,0x1.a42f340000000p+0f,-0x1.968c740000000p+3f,0x1.1cf60e0000000p+2f,0x1.689c460000000p+0f,-0x1.540d800000000p+1f,0x1.9c55a20000000p-2f,-0x1.eaf3c00000000p-1f,-0x1.b68d760000000p-3f,0x1.3df9280000000p-1f,-0x1.143b660000000p+0f,-0x1.41d11e0000000p+1f,0x1.41b28a0000000p+3f,-0x1.ac13d40000000p-1f,0x1.6356f00000000p+0f,0x1.a6da3c0000000p+1f,0x1.001aca0000000p+2f,-0x1.fc05660000000p+3f,0x1.804f2a0000000p-1f,-0x1.f680960000000p-1f,-0x1.c389820000000p-2f,-0x1.00a4c40000000p+0f,0x1.9cccd80000000p+2f,-0x1.14e7320000000p+1f,-0x1.3b38de0000000p-1f,-0x1.b762f40000000p+0f,-0x1.655f280000000p+1f,0x1.d1d4f80000000p+2f,-0x1.bb71640000000p+0f,0x1.395bc00000000p-1f,0x1.3a783a0000000p+1f,0x1.dd51840000000p+1f,-0x1.9216000000000p+3f,0x1.2c18b40000000p+1f,-0x1.681c9c0000000p-2f,-0x1.28a5260000000p-1f,0x1.ce9ec20000000p-3f,0x1.c5f2b20000000p+2f,-0x1.03bd820000000p+1f,-0x1.0b18840000000p-1f,-0x1.2c64d40000000p-3f,-0x1.e3d2160000000p-1f,-0x1.9f7cf20000000p+0f,0x1.df79200000000p-1f,0x1.c10a4a0000000p-3f,0x1.c9d1c80000000p+2f,0x1.a2d1dc0000000p+2f,-0x1.fb7e200000000p+3f,0x1.98ac180000000p+1f,-0x1.2da5b80000000p+1f,-0x1.2ceeb20000000p+3f,-0x1.91c3740000000p+2f,0x1.6e64cc0000000p+4f,-0x1.231e3a0000000p+1f,0x1.cb7a860000000p-1f,0x1.a3a0640000000p+0f,-0x1.31cf7c0000000p+2f,-0x1.15ec800000000p+3f,0x1.1b113c0000000p+1f,0x1.29a07a0000000p+1f,0x1.334ff40000000p-1f,0x1.efda5c0000000p+1f,0x1.22fb4a0000000p+0f,-0x1.b1bf080000000p+0f,-0x1.86576c0000000p-1f,-0x1.1a2ace0000000p+3f,-0x1.6c602c0000000p+2f,0x1.1ed7460000000p+3f,-0x1.19dbbe0000000p+0f,0x1.686bf40000000p+1f,0x1.6395040000000p+3f,0x1.b24d200000000p+1f,-0x1.84c1fc0000000p+2f,-0x1.6e10bc0000000p+1f,-0x1.aa50520000000p-1f,-0x1.b5492c0000000p+0f,0x1.e463220000000p+2f,-0x1.4904520000000p+2f,0x1.136d5e0000000p+1f,-0x1.65a0b00000000p+1f,-0x1.35f7440000000p-1f,-0x1.294cf80000000p+2f,0x1.5bd1d20000000p+1f,0x1.82b7cc0000000p-2f,0x1.751ae40000000p-1f,0x1.b90dec0000000p+1f,0x1.f065b20000000p+0f,0x1.ba875a0000000p-5f,-0x1.7f5b860000000p-2f,-0x1.1795be0000000p+0f,-0x1.18f9040000000p+2f,-0x1.a152560000000p-1f,-0x1.63b02a0000000p+2f,0x1.6a9c9e0000000p+1f,0x1.732cca0000000p-2f,0x1.cf01260000000p-1f,-0x1.88b99a0000000p+1f,0x1.009a3e0000000p+3f,-0x1.3019520000000p+1f,0x1.cdd92c0000000p-1f,0x1.ce4e700000000p-5f,0x1.bdc47c0000000p+0f,-0x1.54077a0000000p+1f,0x1.9310560000000p-2f,-0x1.37055e0000000p-3f,0x1.d084cc0000000p-1f,-0x1.a275160000000p+0f,0x1.ead7080000000p+3f,-0x1.75fde80000000p+1f,-0x1.2c15260000000p-2f,-0x1.6a60e20000000p+0f,0x1.7498e40000000p+1f,-0x1.bc0b600000000p+4f,-0x1.13816c0000000p-1f,0x1.243fde0000000p-3f,-0x1.ba15d80000000p-7f,0x1.799e080000000p+0f,0x1.21b9b40000000p+4f,0x1.13cae20000000p-2f,0x1.fec14c0000000p-2f,0x1.d8750e0000000p-4f,-0x1.5bf7560000000p+1f,-0x1.7093100000000p+2f,0x1.76d9740000000p+1f,-0x1.b2ae220000000p-4f,-0x1.677a2e0000000p+1f,0x1.ec73d60000000p+1f,-0x1.23998c0000000p+5f,0x1.147d160000000p+3f,0x1.cffca60000000p-1f,0x1.e82f2c0000000p+1f,-0x1.49c4da0000000p+2f,0x1.fda2fc0000000p+5f,0x1.8b74f80000000p+0f,-0x1.4c62460000000p-2f,0x1.b4adf00000000p-2f,-0x1.07c4700000000p+3f,-0x1.493f180000000p+5f,-0x1.430d540000000p-6f,-0x1.5bee160000000p+0f,-0x1.0006540000000p-2f,0x1.2e69460000000p+3f,0x1.c8e0420000000p+3f,-0x1.2e131c0000000p+3f,0x1.31a3c20000000p-4f,0x1.cd76d20000000p+1f,-0x1.475e260000000p+2f,0x1.a833c60000000p+4f,-0x1.e2f9360000000p+2f,-0x1.204ce20000000p+0f,-0x1.2535180000000p+2f,0x1.fbf6520000000p+2f,-0x1.547f480000000p+5f,-0x1.2eee660000000p+2f,0x1.299c0a0000000p-2f,-0x1.b8ed0a0000000p-2f,0x1.97ca2e0000000p+2f,0x1.a22c140000000p+4f,0x1.62b62e0000000p+1f,0x1.94171e0000000p+0f,0x1.0a3e660000000p-2f,-0x1.23557c0000000p+3f,-0x1.5494540000000p+3f,0x1.1b21cc0000000p+3f,-0x1.fb4e300000000p-5f,-0x1.b8626a0000000p+0f,0x1.7397240000000p+1f,-0x1.2c57820000000p+2f,0x1.d4ea6a0000000p+0f,0x1.08b48c0000000p-1f,0x1.1fb0780000000p+1f,-0x1.6c10bc0000000p+2f,0x1.1b8c9a0000000p+2f,0x1.da63820000000p+1f,-0x1.0bff8e0000000p-3f,-0x1.01bdec0000000p-4f,0x1.849c2e0000000p-2f,-0x1.ac87b00000000p-1f,-0x1.7eb7440000000p+1f,-0x1.5f33320000000p-1f,-0x1.7d8cb80000000p-4f,0x1.30d4800000000p+1f,0x1.585f2c0000000p+0f,-0x1.2ce06a0000000p+1f,0x1.44e6d40000000p-4f,-0x1.9e71660000000p-3f,0x1.6dd6800000000p+1f,-0x1.273e540000000p+4f,-0x1.2a9c240000000p+1f,0x1.8020640000000p-5f,-0x1.1ce1c80000000p-5f,-0x1.12bb300000000p+1f,0x1.6df0240000000p+5f,0x1.26addc0000000p+1f,0x1.78ef540000000p-4f,0x1.4970d20000000p-3f,-0x1.55bd600000000p+0f,-0x1.2808780000000p+5f,-0x1.d9ad7a0000000p+1f,-0x1.ca84440000000p-5f,-0x1.31c7c20000000p-6f,0x1.2e7bbc0000000p-1f,0x1.35022e0000000p+3f,0x1.08655c0000000p+2f,-0x1.9c98c60000000p-6f,0x1.5a30780000000p-1f,-0x1.f5eab60000000p+2f,0x1.4ef55a0000000p+5f,0x1.3e8cd40000000p+2f,-0x1.447a500000000p-3f,-0x1.8bf3aa0000000p-9f,0x1.2ce3020000000p+2f,-0x1.9fa0a60000000p+6f,-0x1.a236180000000p-2f,-0x1.19e56e0000000p-2f,-0x1.d222340000000p-2f,0x1.5499fa0000000p+2f,0x1.49d6560000000p+6f,0x1.1b79700000000p+2f,0x1.bf16be0000000p-3f,0x1.527d0a0000000p-4f,-0x1.0d0fd40000000p+1f,-0x1.4357e20000000p+4f,-0x1.447a5e0000000p+3f,0x1.23f0000000000p-5f,-0x1.f5daee0000000p-1f,0x1.d22a7e0000000p+2f,-0x1.fd83ac0000000p+4f,-0x1.4619e60000000p+1f,0x1.ebc8240000000p-3f,0x1.e8dade0000000p-2f,-0x1.7e9f380000000p+1f,0x1.3ec40c0000000p+6f,-0x1.ca3bb60000000p+2f,0x1.eaad8c0000000p-3f,0x1.22e6720000000p-2f,-0x1.c57caa0000000p+2f,-0x1.ef17a00000000p+5f,0x1.9fac7c0000000p+1f,-0x1.4c36e20000000p-2f,-0x1.98319e0000000p-4f,0x1.5dec620000000p+1f,0x1.b932b00000000p+3f,0x1.e330580000000p+2f,0x1.045dd60000000p-5f,0x1.0d7d480000000p-1f,-0x1.27f66a0000000p+1f,0x1.fa16640000000p+2f,-0x1.aca28a0000000p-4f,-0x1.08ce2c0000000p-3f,-0x1.dd178c0000000p-2f,0x1.d5a7f20000000p-2f,-0x1.42aabe0000000p+4f,0x1.527b6a0000000p+2f,-0x1.23cfca0000000p-4f,0x1.8f13920000000p-9f,0x1.8b430c0000000p+1f,0x1.e7e6f20000000p+3f,-0x1.ffbca60000000p+1f,0x1.8d7bea0000000p-3f,0x1.93958e0000000p-5f,-0x1.39356c0000000p+0f,-0x1.7204c40000000p+1f,-0x1.88b86a0000000p+0f,-0x1.dff9940000000p-5f};
static const float extra_lift[]={0x1.acabc40000000p-12f,-0x1.1312de0000000p-10f,0x1.ffbd4e0000000p-15f,-0x1.d7c6a40000000p-12f,-0x1.ffb4760000000p-11f,-0x1.f34df60000000p-8f,0x1.f18e860000000p-10f,-0x1.8b45f60000000p-15f,0x1.6f0aba0000000p-10f,0x1.baff000000000p-8f,0x1.a4e63c0000000p-8f,-0x1.6a1b000000000p-11f,-0x1.dfcbaa0000000p-15f,-0x1.13007e0000000p-8f,-0x1.d922380000000p-11f,-0x1.34240e0000000p-11f,0x1.f2e1520000000p-13f,0x1.5ad8e80000000p-15f,0x1.c974580000000p-12f,-0x1.a693640000000p-9f,0x1.456d400000000p-8f,0x1.035da20000000p-9f,-0x1.38adb40000000p-13f,0x1.0fd8b20000000p-11f,-0x1.c363a00000000p-10f,0x1.a3b1c80000000p-7f,-0x1.5f3fa00000000p-9f,0x1.9f029e0000000p-14f,0x1.e3167a0000000p-12f,-0x1.141c2e0000000p-6f,-0x1.03d71e0000000p-6f,-0x1.4afc5e0000000p-11f,0x1.626d500000000p-13f,0x1.581f180000000p-8f,0x1.e2bb0e0000000p-8f,0x1.25cd620000000p-9f,0x1.20e96c0000000p-14f,-0x1.d2385e0000000p-14f,0x1.40245e0000000p-9f,0x1.9c6da80000000p-8f,-0x1.3800e20000000p-7f,-0x1.7c95980000000p-11f,0x1.3c7ddc0000000p-14f,-0x1.87607a0000000p-12f,0x1.423fdc0000000p-8f,-0x1.d4e5680000000p-8f,-0x1.202b400000000p-11f,0x1.1a2d1e0000000p-14f,-0x1.6cee920000000p-9f,0x1.05688a0000000p-6f,0x1.e3aada0000000p-7f,0x1.c6a0600000000p-9f,-0x1.370eb40000000p-12f,-0x1.ed09640000000p-13f,-0x1.5659ec0000000p-7f,-0x1.2a98ae0000000p-9f,-0x1.c306d20000000p-11f,0x1.2edb040000000p-13f,-0x1.6a4e800000000p-8f,-0x1.6b61860000000p-8f,0x1.19e2980000000p-8f,-0x1.ba99be0000000p-13f,0x1.6dbb380000000p-17f,0x1.16cb160000000p-12f,-0x1.406a8e0000000p-9f,0x1.c9f6660000000p-10f,0x1.5970540000000p-10f,-0x1.df4ada0000000p-14f,0x1.1022560000000p-10f,-0x1.6611d40000000p-8f,-0x1.5e85860000000p-8f,-0x1.12e7360000000p-9f,0x1.7a725c0000000p-13f,-0x1.e89ec80000000p-11f,0x1.fa5cea0000000p-9f,0x1.764cb20000000p-11f,0x1.137b500000000p-11f,-0x1.3383360000000p-14f,0x1.600fba0000000p-9f,0x1.3da4da0000000p-9f,0x1.6c3a380000000p-9f,0x1.7f9a780000000p-10f,-0x1.5b04a60000000p-14f,0x1.19e6f40000000p-9f,-0x1.3bc4120000000p-9f,-0x1.04ad9a0000000p-8f,-0x1.002d5e0000000p-9f,0x1.2b87f40000000p-13f,-0x1.7d8cd40000000p-9f,0x1.6ae0e20000000p-10f,0x1.ebce1e0000000p-11f,-0x1.f093c80000000p-14f,-0x1.522a560000000p-14f,0x1.4a3d7e0000000p-9f,0x1.0d25d80000000p-9f,0x1.f2052a0000000p-13f,0x1.03aabe0000000p-11f,0x1.3583d00000000p-16f,-0x1.30ce980000000p-10f,-0x1.c47d7a0000000p-11f,-0x1.7b81de0000000p-7f,-0x1.c18fd60000000p-9f,0x1.7a0d960000000p-13f,-0x1.03cc4a0000000p-8f,0x1.2ff7000000000p-7f,0x1.f2e9ba0000000p-7f,0x1.af40ee0000000p-9f,-0x1.10f1420000000p-12f,0x1.72227c0000000p-9f,-0x1.cf023c0000000p-9f,-0x1.5bd8f20000000p-9f,0x1.4841ec0000000p-9f,0x1.9e13220000000p-14f,-0x1.67e6180000000p-9f,-0x1.2be9da0000000p-7f,-0x1.fd7d7e0000000p-11f,-0x1.0a1fee0000000p-9f,-0x1.b187840000000p-17f,0x1.13bce40000000p-9f,0x1.8957280000000p-9f,0x1.d3cd660000000p-7f,0x1.871f1a0000000p-9f,-0x1.ab5c360000000p-14f,0x1.665c980000000p-10f,-0x1.6b30d60000000p-7f,-0x1.26c2140000000p-6f,-0x1.d22e040000000p-10f,0x1.219a320000000p-14f,0x1.d16cb00000000p-9f,0x1.ad96ce0000000p-9f,0x1.6a7c6e0000000p-9f,-0x1.03f8980000000p-8f,0x1.ea32940000000p-15f,-0x1.5e2f5a0000000p-9f,0x1.6860120000000p-7f,0x1.00f1dc0000000p-10f,0x1.3f1f800000000p-9f,-0x1.031b120000000p-15f,-0x1.ebaeca0000000p-12f,-0x1.77f8b80000000p-9f,-0x1.6d9c260000000p-8f,-0x1.0a6ab60000000p-10f,-0x1.49a89c0000000p-21f,0x1.e769040000000p-12f,0x1.19bba20000000p-8f,0x1.d1d2700000000p-8f,0x1.bff4280000000p-12f,0x1.08f7a40000000p-14f,-0x1.cd089a0000000p-9f,-0x1.7606d40000000p-10f,-0x1.7fce2e0000000p-10f,0x1.a58d3c0000000p-10f,-0x1.7e4ef40000000p-14f,0x1.82a38e0000000p-9f,-0x1.d1658c0000000p-9f,-0x1.7f3a0a0000000p-14f,-0x1.de7cd60000000p-11f,0x1.fa9ace0000000p-16f,-0x1.003b8e0000000p-11f,0x1.3969160000000p-11f,-0x1.810f860000000p-10f,0x1.c12c400000000p-11f,-0x1.6da5d20000000p-13f,0x1.db80a00000000p-9f,0x1.2e635a0000000p-10f,0x1.2c64540000000p-9f,-0x1.8ff2500000000p-10f,0x1.4ac9aa0000000p-12f,0x1.5e48da0000000p-11f,-0x1.267eaa0000000p-11f,0x1.6e76ee0000000p-16f,-0x1.9555c80000000p-11f,-0x1.afa8620000000p-13f,-0x1.5ea6400000000p-12f,-0x1.0156ee0000000p-9f,-0x1.87a4260000000p-13f,0x1.7581ea0000000p-10f,0x1.1291220000000p-14f,-0x1.dc97c40000000p-9f,0x1.b605120000000p-12f,0x1.29fcac0000000p-8f,-0x1.084cb80000000p-9f,0x1.b2734c0000000p-12f,-0x1.5f88d20000000p-7f,-0x1.d38d3a0000000p-9f,-0x1.94ad960000000p-8f,0x1.61f97c0000000p-9f,-0x1.7ba6740000000p-11f,-0x1.f6cb300000000p-10f,0x1.4ef0020000000p-10f,-0x1.69fbbe0000000p-11f,0x1.1b20d80000000p-8f,0x1.ea8a260000000p-12f,0x1.9abc840000000p-16f,0x1.5e9a680000000p-8f,0x1.a876020000000p-12f,-0x1.449bd60000000p-8f,-0x1.5458b60000000p-13f,0x1.8010b00000000p-7f,-0x1.33fce40000000p-12f,-0x1.7e874e0000000p-8f,0x1.5f65ac0000000p-9f,-0x1.3c01a60000000p-12f,0x1.33083e0000000p-7f,0x1.2283ea0000000p-8f,0x1.e61b160000000p-8f,-0x1.109fae0000000p-8f,0x1.fb4d4c0000000p-12f,0x1.8127800000000p-8f,-0x1.2be5620000000p-10f,0x1.6d80e40000000p-11f,-0x1.b5b8e60000000p-9f,-0x1.3783b00000000p-12f,-0x1.c2fd380000000p-9f,-0x1.9731e40000000p-8f,-0x1.b9672e0000000p-12f,0x1.38b7e40000000p-8f,0x1.fb6ca60000000p-14f,-0x1.67fb260000000p-7f,0x1.ff33f80000000p-13f,0x1.6d0dfc0000000p-9f,-0x1.8edda40000000p-10f,0x1.bf799a0000000p-15f,-0x1.2a18720000000p-9f,-0x1.0abd2c0000000p-9f,-0x1.dcf51c0000000p-9f,0x1.86c9d40000000p-9f,-0x1.a674b80000000p-15f,-0x1.2d93240000000p-8f,0x1.0e0ea80000000p-11f,0x1.ab4ed20000000p-14f,-0x1.a1227e0000000p-13f,0x1.3f3afc0000000p-17f,0x1.e6982e0000000p-9f,0x1.61e5f00000000p-9f,0x1.3c48aa0000000p-13f,-0x1.4734840000000p-10f,-0x1.00898c0000000p-16f,0x1.7e8abe0000000p-9f,-0x1.4765da0000000p-12f,0x1.578cf20000000p-12f,-0x1.88b0e60000000p-10f,0x1.b7e10a0000000p-13f,0x1.7ba8f80000000p-9f,-0x1.8313e40000000p-13f,0x1.d84d9a0000000p-15f,0x1.26e59e0000000p-10f,-0x1.109a5a0000000p-11f,-0x1.76a9900000000p-9f,-0x1.7bd4b00000000p-12f,-0x1.11169c0000000p-12f,0x1.6ed2f40000000p-11f,0x1.b90e340000000p-12f,0x1.2d1f6c0000000p-8f,0x1.ce0a160000000p-13f,0x1.faf3460000000p-16f,-0x1.44afa80000000p-12f,-0x1.cc632c0000000p-14f,-0x1.5028d60000000p-8f,0x1.9fc4460000000p-14f,-0x1.1ef8d80000000p-10f,0x1.0d61140000000p-8f,-0x1.f30cbe0000000p-12f,-0x1.9503320000000p-8f,0x1.46f8800000000p-11f,0x1.4838f00000000p-18f,-0x1.42f8ec0000000p-9f,0x1.359e680000000p-10f,0x1.09dcb20000000p-11f,0x1.1c0fde0000000p-10f,0x1.8266360000000p-11f,-0x1.6d9a2a0000000p-9f,-0x1.eb6b780000000p-11f,-0x1.686a940000000p-8f,-0x1.c286160000000p-11f,-0x1.1896a20000000p-13f,0x1.20cfba0000000p-10f,0x1.e1be9c0000000p-13f,0x1.9c8ca20000000p-7f,-0x1.262e300000000p-13f,0x1.a002b20000000p-10f,-0x1.f462260000000p-9f,0x1.7b8f200000000p-12f,0x1.9e9cf40000000p-9f,-0x1.ef8f620000000p-11f,-0x1.953bea0000000p-11f,0x1.9ab5020000000p-10f,-0x1.daecb60000000p-11f,0x1.234df60000000p-7f,-0x1.ee729e0000000p-11f,-0x1.e247da0000000p-12f,0x1.e6c6120000000p-9f,0x1.70d0c40000000p-11f,-0x1.083fbc0000000p-8f,0x1.4ec44a0000000p-10f,0x1.525ed00000000p-13f,-0x1.779bbc0000000p-10f,-0x1.48aad40000000p-13f,-0x1.332b4c0000000p-7f,-0x1.065dee0000000p-13f,-0x1.bec8ae0000000p-11f,0x1.3dafce0000000p-10f,-0x1.79019a0000000p-14f,0x1.107d100000000p-13f,0x1.0ad6fe0000000p-11f,0x1.8b7bb00000000p-11f,-0x1.f8212e0000000p-13f,0x1.e0bca60000000p-13f,-0x1.ae5ac00000000p-8f,0x1.260dba0000000p-12f,-0x1.4ad0040000000p-18f,-0x1.a8465c0000000p-10f,-0x1.6b75900000000p-13f,0x1.4551460000000p-8f,-0x1.9089b20000000p-11f,-0x1.4e8c9a0000000p-14f,0x1.5032e20000000p-11f,0x1.13a48a0000000p-15f,0x1.f3507c0000000p-10f,0x1.e3a99a0000000p-13f};

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct {
    double hllc,total,guarded,gas_limits,tracer_limits,retries;
    double min_dt,max_dt,steps,peak_conservation;
    double skipped_tiles,linear_tiles,visited_tiles;
    double rhs_seconds,decode_seconds,gas_seconds;
} FastReceipt;

typedef struct {
    float test[4][80], lift[4][80], input[4][80], output[4][4];
    float bias[4], centered_bias[4], tangent[80], tangent_lift[4];
    float quiet, linear, tracer_slack;
    int nh, compensate;
} TileMap;

static double wall_clock(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (double)ts.tv_sec+1e-9*ts.tv_nsec;
}

static inline float dot80(const float *a,const float *b) {
#if defined(__aarch64__)
    float32x4_t accum[4]={vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0)};
    for (int i=0;i<80;i+=16) {
        accum[0]=vfmaq_f32(accum[0],vld1q_f32(a+i),vld1q_f32(b+i));
        accum[1]=vfmaq_f32(accum[1],vld1q_f32(a+i+4),vld1q_f32(b+i+4));
        accum[2]=vfmaq_f32(accum[2],vld1q_f32(a+i+8),vld1q_f32(b+i+8));
        accum[3]=vfmaq_f32(accum[3],vld1q_f32(a+i+12),vld1q_f32(b+i+12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(accum[0],accum[1]),vaddq_f32(accum[2],accum[3])));
#else
    float total=0.f;
    for (int i=0;i<80;++i) total+=a[i]*b[i];
    return total;
#endif
}

static inline float rational32(float a) { return .5f*(a+a/(1.f+a*a)); }

static inline float pressure32(const float *q,float gamma) {
    return (gamma-1.f)*(q[3]-.5f*(q[1]*q[1]+q[2]*q[2])/q[0]);
}

static inline void cell_means(const float *work,float *mean) {
    for (int v=0;v<5;++v) {
        double sum=0.;
        for (int k=v;k<80;k+=5) sum+=work[k];
        mean[v]=(float)(sum/16.);
    }
}

static int repair(float *work,float gamma,float slack,int gas_bad,int tracer_bad,FastReceipt *stats) {
    const float eps=1e-8f;
    float mean[5];
    cell_means(work,mean);
    const float bound=slack*fmaxf(1.f,mean[0]);
    if (!(mean[0]>eps) || !(pressure32(mean,gamma)>eps) ||
        mean[4]<-bound || mean[4]>mean[0]+bound) return 1;
    if (gas_bad) {
        ++stats->gas_limits;
        float theta=1.f;
        for (int k=0;k<80;k+=5) {
            if (work[k]<eps) theta=fminf(theta,(mean[0]-eps)/(mean[0]-work[k])*(1.f-2e-6f));
        }
        for (int k=0;k<80;k+=5) {
            float q[4];
            for (int v=0;v<4;++v) q[v]=mean[v]+theta*(work[k+v]-mean[v]);
            if (pressure32(q,gamma)>eps) continue;
            float lo=0.f,hi=theta;
            for (int it=0;it<24;++it) {
                float mid=.5f*(lo+hi);
                for (int v=0;v<4;++v) q[v]=mean[v]+mid*(work[k+v]-mean[v]);
                if (pressure32(q,gamma)>eps) lo=mid; else hi=mid;
            }
            theta=lo;
        }
        for (int k=0;k<80;k+=5) {
            for (int v=0;v<4;++v) work[k+v]=mean[v]+theta*(work[k+v]-mean[v]);
            tracer_bad |= work[k+4]>work[k]+bound;
        }
    }
    if (tracer_bad) {
        ++stats->tracer_limits;
        const float fraction=mean[4]/mean[0];
        float theta=1.f;
        for (int k=0;k<80;k+=5) {
            float base=fraction*work[k], delta=work[k+4]-base;
            if (work[k+4]<0.f) theta=fminf(theta,-base/delta);
            else if (work[k+4]>work[k]) theta=fminf(theta,(work[k]-base)/delta);
        }
        theta=fmaxf(0.f,theta)*(1.f-2e-6f);
        for (int k=0;k<80;k+=5) {
            float base=fraction*work[k];
            work[k+4]=base+theta*(work[k+4]-base);
        }
    }
    return 0;
}

static inline __attribute__((always_inline)) int decode4(
    float *dest, const float *state, const float *mid, const float *rate,
    float *next_low,const float *state_low,const float *mid_low,
    int nx,int ny,float dt,float gamma,const TileMap *map,int nh,int stage,int compensate,FastReceipt *stats) {
    float work[80],centered[80],anchor[20],local_low[80];
    size_t skipped=0,linear=0,visited=0;
    for (int y=0;y<ny;y+=4) {
        for (int x=0;x<nx;x+=4) {
            for (int row=0;row<4;++row) {
                size_t start=((size_t)(y+row)*nx+x)*5;
                float *out=work+row*20;
                if (stage==0) memcpy(out,state+start,20*sizeof(float));
                else if (compensate) {
                    for (int k=0;k<20;++k) {
                        size_t i=start+k;
                        double a=(double)state[i]+state_low[i], inc=(double)dt*rate[i];
                        double value=stage==1 ? a+inc : a+.5*((double)mid[i]+mid_low[i]-a+inc);
                        out[k]=(float)value;
                        local_low[row*20+k]=(float)(value-(double)out[k]);
                    }
                } else {
#if defined(__aarch64__)
                    float32x4_t step=vdupq_n_f32(dt);
                    for (int k=0;k<20;k+=4) {
                        size_t i=start+k;
                        float32x4_t a=vld1q_f32(state+i),r=vld1q_f32(rate+i);
                        if (stage==1) vst1q_f32(out+k,vfmaq_f32(a,step,r));
                        else {
                            float32x4_t delta=vsubq_f32(vld1q_f32(mid+i),a);
                            vst1q_f32(out+k,vfmaq_n_f32(a,vfmaq_f32(delta,step,r),.5f));
                        }
                    }
#else
                    for (int k=0;k<20;++k) {
                        size_t i=start+k;
                        out[k]=stage==1 ? state[i]+dt*rate[i] : state[i]+.5f*(mid[i]-state[i]+dt*rate[i]);
                    }
#endif
                }
            }
            ++visited;
            for (int i=0;i<20;++i) anchor[i]=work[i%5];
            float range=0.f;
#if defined(__aarch64__)
            float32x4_t ext=vdupq_n_f32(0.f);
            for (int row=0;row<80;row+=20) {
                for (int k=0;k<20;k+=4) {
                    float32x4_t diff=vsubq_f32(vld1q_f32(work+row+k),vld1q_f32(anchor+k));
                    vst1q_f32(centered+row+k,diff);
                    ext=vmaxq_f32(ext,vabsq_f32(diff));
                }
            }
            range=vmaxvq_f32(ext);
#else
            for (int k=0;k<80;++k) {
                centered[k]=work[k]-anchor[k%20];
                range=fmaxf(range,fabsf(centered[k]));
            }
#endif
            if (range<=map->quiet) ++skipped;
            else {
                float extra[4];
                for(int j=0;j<4;j++)extra[j]=dot80(extra_test+j*80,centered);
                float coeff[4];
                for (int j=0;j<4;++j) coeff[j]=dot80(map->test[j],centered);
                if (nh==4) {
                    if (range<=map->linear) {
                        ++linear;
                        float v=dot80(map->tangent,centered);
                        for (int j=0;j<4;++j) coeff[j]+=map->tangent_lift[j]*v;
                    } else {
                        for (int h=0;h<4;++h) {
                            float z=dot80(map->input[h],centered);
                            float hidden=rational32(map->bias[h]+z)-map->centered_bias[h];
                            for (int j=0;j<4;++j) coeff[j]+=map->output[h][j]*hidden;
                        }
                    }
                }
                for (int k=0;k<80;++k) {
                    float v=coeff[0]*map->lift[0][k]+coeff[1]*map->lift[1][k]+
                            coeff[2]*map->lift[2][k]+coeff[3]*map->lift[3][k];
                    for(int j=0;j<4;j++)v+=extra[j]*extra_lift[80*j+k];
                    if (compensate && stage!=0) {
                        double value=(double)work[k]+local_low[k]+v;
                        work[k]=(float)value;
                        local_low[k]=(float)(value-work[k]);
                    } else work[k]+=v;
                }
            }
            int gas_bad=0,tracer_bad=0;
            for (int k=0;k<80;k+=5) {
                const float a=work[k],u=work[k+1],v=work[k+2],e=work[k+3],q=work[k+4];
                gas_bad |= !(a>1e-8f && a*(e-4e-8f)>.5f*(u*u+v*v));
                tracer_bad |= q < -map->tracer_slack || q>a+map->tracer_slack;
            }
            if ((gas_bad || tracer_bad) && repair(work,gamma,map->tracer_slack,gas_bad,tracer_bad,stats)) return 1;
            for (int row=0;row<4;++row) {
                size_t start=((size_t)(y+row)*nx+x)*5;
                memcpy(dest+start,work+20*row,20*sizeof(float));
                if (compensate) {
                    if (stage==0 || gas_bad || tracer_bad) memset(next_low+start,0,20*sizeof(float));
                    else memcpy(next_low+start,local_low+20*row,20*sizeof(float));
                }
            }
        }
    }
    stats->skipped_tiles+=skipped;
    stats->linear_tiles+=linear;
    stats->visited_tiles+=visited;
    return 0;
}

#define STAGE_CALL(s) (map->compensate ? (map->nh ? decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,4,s,1,stats) : decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,0,s,1,stats)) : (map->nh ? decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,4,s,0,stats) : decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,0,s,0,stats)))

static int decode(float *dest,const float *state,const float *mid,const float *rate,
                  float *next_low,const float *state_low,const float *mid_low,
                  int nx,int ny,float dt,float gamma,const TileMap *map,int stage,FastReceipt *stats) {
    if (stage==1) return STAGE_CALL(1);
    if (stage==2) return STAGE_CALL(2);
    return STAGE_CALL(0);
}

static inline double gas_cache(const float *q,RmiGasF *g,size_t cells,float gamma,
                               double dx,double dy,RmiGasF inlet,int waves) {
    float x=0.f,y=0.f;
    if (rmi_prepare_gas_f(gamma,q,g,cells,waves ? &x:NULL,waves ? &y:NULL)) return NAN;
    x=fmaxf(x,fabsf(inlet.u)+inlet.a);
    y=fmaxf(y,fabsf(inlet.v)+inlet.a);
    return (double)x/dx+(double)y/dy;
}

int rmi_float_solve(int nx,int ny,double dx,double dy,double gamma,double cfl,
        const float *initial,const float *inflow,int frames,const double *times,
        const TileMap *map,int mode,float tolerance,float *output,double *budgets,
        double *steps,int maxsteps,FastReceipt *stats) {
    size_t cells=(size_t)nx*ny,dim=5*cells;
    if (nx<4 || ny<4 || nx%4 || ny%4) return 9;
    float *memory=malloc((4+3*map->compensate)*dim*sizeof(float));
    RmiGasF *g=malloc(cells*sizeof(*g)),inlet;
    if (!memory || !g) {free(memory);free(g);return 1;}
    float *state=memory,*mid=state+dim,*next=mid+dim,*rate=next+dim;
    float *state_low=rate+dim,*mid_low=state_low+(map->compensate?dim:0),
          *next_low=mid_low+(map->compensate?dim:0);
    memset(stats,0,sizeof(*stats));
    stats->min_dt=INFINITY;
    int rc=0,it=0;
    double t=0.,integral[5]={0},start[5]={0},area=dx*dy;
    if (rmi_gas_f((float)gamma,inflow,&inlet) ||
        decode(state,initial,NULL,NULL,state_low,NULL,NULL,nx,ny,0.f,(float)gamma,map,0,stats)) {
        rc=2;goto done;
    }
    for (size_t k=0;k<dim;++k) start[k%5]+=initial[k];
    double wave=gas_cache(state,g,cells,(float)gamma,dx,dy,inlet,1);
    for (int frame=0;frame<frames;++frame) {
        const double stop=times[frame];
        while (stop-t>1e-14) {
            if (it>=maxsteps || !isfinite(wave) || wave<=0.) {rc=3;goto done;}
            double dt=fmin(cfl/wave,stop-t);
            double first[5],second[5];
            int attempt;
            for (attempt=0;attempt<13;++attempt) {
                if (attempt) wave=gas_cache(state,g,cells,(float)gamma,dx,dy,inlet,1);
                if (!isfinite(wave)) break;
                size_t calls=0;
                double when=wall_clock();
                rmi_rhs_f(state,g,nx,ny,(float)dx,(float)dy,inflow,inlet,rate,first,mode,tolerance,&calls);
                stats->rhs_seconds+=wall_clock()-when;
                stats->hllc+=calls;stats->total+=(size_t)ny*(2*nx-1);
                when=wall_clock();
                const int bad1=decode(mid,state,NULL,rate,mid_low,state_low,NULL,nx,ny,(float)dt,
                                     (float)gamma,map,1,stats);
                stats->decode_seconds+=wall_clock()-when;
                if (!bad1) {
                    when=wall_clock();
                    double midwave=gas_cache(mid,g,cells,(float)gamma,dx,dy,inlet,0);
                    stats->gas_seconds+=wall_clock()-when;
                    if (isfinite(midwave)) {
                        calls=0;
                        when=wall_clock();
                        rmi_rhs_f(mid,g,nx,ny,(float)dx,(float)dy,inflow,inlet,rate,second,mode,tolerance,&calls);
                        stats->rhs_seconds+=wall_clock()-when;
                        stats->hllc+=calls;stats->total+=(size_t)ny*(2*nx-1);
                        when=wall_clock();
                        const int bad2=decode(next,state,mid,rate,next_low,state_low,mid_low,nx,ny,(float)dt,
                                             (float)gamma,map,2,stats);
                        stats->decode_seconds+=wall_clock()-when;
                        if (!bad2) {
                            when=wall_clock();
                            wave=gas_cache(next,g,cells,(float)gamma,dx,dy,inlet,1);
                            stats->gas_seconds+=wall_clock()-when;
                            if (isfinite(wave)) break;
                        }
                    }
                }
                ++stats->retries;
                dt*=.5;
            }
            if (attempt==13 || !isfinite(wave) || !(dt>0.) || t+dt==t) {rc=4;goto done;}
            float *tmp=state;state=next;next=tmp;
            if (map->compensate) {tmp=state_low;state_low=next_low;next_low=tmp;}
            for (int k=0;k<5;++k) integral[k]+=.5*dt*(first[k]+second[k]);
            t+=dt;steps[it++]=dt;stats->steps=it;
            stats->min_dt=fmin(stats->min_dt,dt);stats->max_dt=fmax(stats->max_dt,dt);
        }
        t=stop;
        double finish[5]={0};
        for (size_t k=0;k<dim;++k) {
            double u=state[k];
            if (map->compensate) u+=state_low[k];
            finish[k%5]+=u;
            output[(size_t)frame*dim+k]=(float)u;
        }
        for (int v=0;v<5;++v) {
            double err=area*(finish[v]-start[v])-integral[v];
            budgets[5*frame+v]=err;
            stats->peak_conservation=fmax(stats->peak_conservation,fabs(err));
        }
    }
done:
    free(g);
    free(memory);
    return rc;
}
