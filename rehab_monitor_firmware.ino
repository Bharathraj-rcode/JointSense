#include <Wire.h>
#include <math.h>
#include "RepFeatures.h"   // ← struct defined here, before IDE generates prototypes

const int EMG_PIN  = 34;
const int LO_PLUS  = 32;
const int LO_MINUS = 33;
const int BUZZER   = 25;

#define IMU1_ADDR 0x68
#define IMU2_ADDR 0x69
#define REG_PWR_MGMT_1   0x6B
#define REG_ACCEL_CONFIG 0x1C
#define REG_GYRO_CONFIG  0x1B
#define REG_DLPF_CONFIG  0x1A
#define REG_ACCEL_XOUT_H 0x3B
#define REG_GYRO_XOUT_H  0x43
#define REG_WHO_AM_I     0x75
#define ACCEL_SCALE 16384.0f
#define GYRO_SCALE    131.0f
#define ALPHA           0.96f

void imuWrite(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg); Wire.write(val);
  Wire.endTransmission();
  delay(2);
}

bool imuRead6(uint8_t addr, uint8_t reg, int16_t* out) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  Wire.requestFrom(addr, (uint8_t)6);
  if (Wire.available() < 6) return false;
  for (int i = 0; i < 3; i++)
    out[i] = (int16_t)((Wire.read() << 8) | Wire.read());
  return true;
}

bool imuInit(uint8_t addr) {
  imuWrite(addr, REG_PWR_MGMT_1,   0x00);
  imuWrite(addr, REG_ACCEL_CONFIG, 0x00);
  imuWrite(addr, REG_GYRO_CONFIG,  0x00);
  imuWrite(addr, REG_DLPF_CONFIG,  0x03);
  Wire.beginTransmission(addr);
  Wire.write(REG_WHO_AM_I);
  Wire.endTransmission(false);
  Wire.requestFrom(addr, (uint8_t)1);
  if (!Wire.available()) return false;
  uint8_t id = Wire.read();
  return (id == 0x68 || id == 0x70 || id == 0x12);
}

float cf_a = 0, cf_b = 0;
unsigned long lastCF = 0;
bool cfInit = false;

float accelPitch(float ax, float ay, float az) {
  return atan2f(ay, sqrtf(ax*ax + az*az)) * 180.0f / PI;
}

float getJointAngle() {
  int16_t a[3], g[3];
  float a1ax=0,a1ay=0,a1az=0,a1gy=0;
  float a2ax=0,a2ay=0,a2az=0,a2gy=0;

  if (imuRead6(IMU1_ADDR, REG_ACCEL_XOUT_H, a) &&
      imuRead6(IMU1_ADDR, REG_GYRO_XOUT_H,  g)) {
    a1ax=a[0]/ACCEL_SCALE; a1ay=a[1]/ACCEL_SCALE; a1az=a[2]/ACCEL_SCALE;
    a1gy=g[1]/GYRO_SCALE;
  }
  if (imuRead6(IMU2_ADDR, REG_ACCEL_XOUT_H, a) &&
      imuRead6(IMU2_ADDR, REG_GYRO_XOUT_H,  g)) {
    a2ax=a[0]/ACCEL_SCALE; a2ay=a[1]/ACCEL_SCALE; a2az=a[2]/ACCEL_SCALE;
    a2gy=g[1]/GYRO_SCALE;
  }

  unsigned long now = micros();
  float dt = (now - lastCF) / 1000000.0f;
  if (dt > 0.05f) dt = 0.05f;
  lastCF = now;

  float ap1 = accelPitch(a1ax, a1ay, a1az);
  float ap2 = accelPitch(a2ax, a2ay, a2az);

  if (!cfInit) { cf_a=ap1; cf_b=ap2; cfInit=true; }
  else {
    cf_a = ALPHA*(cf_a + a1gy*dt) + (1-ALPHA)*ap1;
    cf_b = ALPHA*(cf_b + a2gy*dt) + (1-ALPHA)*ap2;
  }
  return fabsf(cf_b - cf_a);
}

float dcX1=0, dcY1=0;
float dcBlock(float x) {
  float y = 0.9975f*(dcY1 + x - dcX1);
  dcX1=x; dcY1=y; return y;
}

float maBuf[8]={0}; int maIdx=0;
float movAvg(float x) {
  maBuf[maIdx%8]=x; maIdx++;
  float s=0; for(int i=0;i<8;i++) s+=maBuf[i]; return s/8.0f;
}

float rmsWin[50]; int rmsIdx=0; float emgRMS=0;
float computeRMS() {
  float s=0; for(int i=0;i<50;i++) s+=rmsWin[i]*rmsWin[i]; return sqrtf(s/50.0f);
}

float baselineRMS=0; bool calibrated=false;
float calibSum=0;    int  calibCount=0;

int   repCount=0;
bool  repIn=false;
float repAngles[200];
float repEmgs[200];
int   repN=0;

unsigned long toneUntil=0;

RepFeatures extractFeatures(float* angles, float* emgs, int n) {
  RepFeatures f;
  f.maxAngle=0; f.minAngle=999;
  for(int i=0;i<n;i++){
    if(angles[i]>f.maxAngle) f.maxAngle=angles[i];
    if(angles[i]<f.minAngle) f.minAngle=angles[i];
  }
  f.rom = f.maxAngle - f.minAngle;

  float smoothSum=0;
  for(int i=1;i<n;i++) smoothSum+=fabsf(angles[i]-angles[i-1]);
  f.smoothness = smoothSum/(n-1);

  float emgSum=0,emgSqSum=0,emgMax=0,emgMin=99999;
  for(int i=0;i<n;i++){
    emgSum+=emgs[i]; emgSqSum+=emgs[i]*emgs[i];
    if(emgs[i]>emgMax) emgMax=emgs[i];
    if(emgs[i]<emgMin) emgMin=emgs[i];
  }
  f.emgRms = sqrtf(emgSqSum/n);
  float mean=emgSum/n, varSum=0;
  for(int i=0;i<n;i++) varSum+=(emgs[i]-mean)*(emgs[i]-mean);
  f.emgStd      = sqrtf(varSum/n);
  f.emgRange    = emgMax-emgMin;
  f.repDuration = n;
  return f;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21,22);
  Wire.setClock(400000);
  pinMode(LO_PLUS,INPUT); pinMode(LO_MINUS,INPUT); pinMode(BUZZER,OUTPUT);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  bool ok1=imuInit(IMU1_ADDR);
  bool ok2=imuInit(IMU2_ADDR);
  Serial.println(ok1 ? "IMU1 OK" : "IMU1 FAIL");
  Serial.println(ok2 ? "IMU2 OK" : "IMU2 FAIL");

  for(int i=0;i<500;i++){ dcBlock(analogRead(EMG_PIN)*(3300.0f/4095.0f)); delay(2); }
  tone(BUZZER,1000,150); delay(200); tone(BUZZER,1500,150);
  lastCF=micros();
  Serial.println("time,joint_angle,raw_emg,emg_filtered,emg_rms,fatigue,reps");
}

void loop() {
  unsigned long now=millis();
  static unsigned long startTime=millis();

  float joint=constrain(getJointAngle(),0,180);

  int raw=0; float filtered=0;
  if(!digitalRead(LO_PLUS)&&!digitalRead(LO_MINUS)){
    raw=analogRead(EMG_PIN);
    filtered=movAvg(dcBlock(raw*(3300.0f/4095.0f)));
  }
  rmsWin[rmsIdx]=fabsf(filtered);
  rmsIdx=(rmsIdx+1)%50;
  emgRMS=computeRMS();

  if(!calibrated&&(now-startTime)<10000){
    calibSum+=emgRMS; calibCount++;
    if((now-startTime)>9900){
      baselineRMS=calibSum/calibCount; calibrated=true;
      tone(BUZZER,2000,80); delay(100); tone(BUZZER,2000,80);
      Serial.print("BASELINE:"); Serial.println(baselineRMS,2);
    }
  }

  int fatigueLevel=0;
  if(calibrated&&baselineRMS>0){
    float ratio=emgRMS/baselineRMS;
    if(ratio>1.7f){ fatigueLevel=2; if(now>toneUntil){tone(BUZZER,800,400);toneUntil=now+400;} }
    else if(ratio>1.4f) fatigueLevel=1;
  }

  if(!repIn&&joint>20)            { repIn=true; repN=0; }
  if(repIn&&repN<200)             { repAngles[repN]=joint; repEmgs[repN]=fabsf(filtered); repN++; }
  if(repIn&&joint<10&&repN>10)    {
    repCount++;
    RepFeatures feat=extractFeatures(repAngles,repEmgs,repN);
    Serial.print("REP_FEAT:");
    Serial.print(feat.maxAngle,1);  Serial.print(",");
    Serial.print(feat.minAngle,1);  Serial.print(",");
    Serial.print(feat.rom,1);       Serial.print(",");
    Serial.print(feat.smoothness,2);Serial.print(",");
    Serial.print(feat.emgRms,1);    Serial.print(",");
    Serial.print(feat.emgStd,1);    Serial.print(",");
    Serial.print(feat.emgRange,1);  Serial.print(",");
    Serial.println(feat.repDuration);
    repIn=false; repN=0;
  }

  Serial.print(now-startTime); Serial.print(",");
  Serial.print(joint,1);       Serial.print(",");
  Serial.print(raw);           Serial.print(",");
  Serial.print(filtered,2);    Serial.print(",");
  Serial.print(emgRMS,1);      Serial.print(",");
  Serial.print(fatigueLevel);  Serial.print(",");
  Serial.println(repCount);

  delay(20);
}