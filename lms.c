#define LMSTAPS 21
#define BETA 0.001

float lmscoef[LMSTAPS];
float lmstaps[LMSTAPS];

void initcoefs() {
  int i;
  for (i=0; i<LMSTAPS; i++)
    lmscoef[i] = 0.0;
}

float lms(float x, float d) {
  int i;

  lmstaps[0] = x;
  float y = 0;
  for (i=0; i<LMSTAPS; i++)
    y += lmstaps[i] * lmscoef[i];

  float error = d - y;

  for (i=0; i<LMSTAPS; i++)
    lmscoef[i] += error * lmstaps[i] * BETA;

  for (i=LMSTAPS-1; i>0; i--)
    lmstaps[i] = lmstaps[i-1];

  return y;
}
