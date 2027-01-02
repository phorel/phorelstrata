#pragma once

// PhorelStrata's version and the logo it shows at a start. STRATA_VERSION stays the engine version the server
// compares features by.
#define PHORELSTRATA_VERSION "0.3.0"

inline constexpr const char* kPhorelstrataBanner = R"x(  @@@@@@@@@@@@@@@@
  @@@@@@@@@@@@@@@@@@
  #######     ########
  #######       ######    ___ _                _ ___ _            _
  *******     ********   | _ \ |_  ___ _ _ ___| |/ __| |_ _ _ __ _| |_ __ _
  *****====**********    |  _/ ' \/ _ \ '_/ -_) |\__ \  _| '_/ _` |  _/ _` |
  ================       |_| |_||_\___/_| \___|_||___/\__|_| \__,_|\__\__,_|
  =======
  -------                  Fast local LLM inference with limited VRAM+RAM
  -------                  version )x" PHORELSTRATA_VERSION R"x(
  -------
)x";
