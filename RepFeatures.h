#pragma once

struct RepFeatures {
  float maxAngle, minAngle, rom, smoothness;
  float emgRms, emgStd, emgRange;
  int   repDuration;
};